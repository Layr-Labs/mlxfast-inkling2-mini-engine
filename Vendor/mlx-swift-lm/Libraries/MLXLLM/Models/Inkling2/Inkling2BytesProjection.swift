// Lossless 4-bit-exponent BF16 weights inside rowProduct and fused segmented/transformed decode/verify kernels (1 to 8 rows).
import Cmlx
import Foundation
import MLX

/// A BF16 `[N, K]` matrix stored in 75 % of the bytes as interleaved 48-byte superblocks
/// (32 weights = 3 consecutive `uint4`s: pre-swizzled sign|mantissa bytes + pre-swizzled
/// 4-bit exponent codes). Code 15 marks an escape (~0.02 % of Inkling 2 Mini's projection
/// weights): its exponent sits in the row's sorted `(column << 8 | exponent)` list, found by
/// binary search. The decoded values are the exact stored BF16 values, so every output bit equals
/// the raw kernel's. Built on the GPU from the loaded weight and verified bit-for-bit before use.
public final class Inkling2BytesRows: @unchecked Sendable {
    public let rows: Int
    public let columns: Int
    public let base: Int
    let packed: MLXArray
    let packedTile: MLXArray?
    let packedPreTile: MLXArray?
    let preEscMask: MLXArray?
    let hasExponentRecords: Bool
    let hasCompactPlanes: Bool
    let preTileSizes: [Int]
    let preTileSK: Int
    let preTileCount: Int
    let escapes: MLXArray
    let rowOffsets: MLXArray

    public var byteCount: Int {
        packed.nbytes + (packedTile?.nbytes ?? 0) + (packedPreTile?.nbytes ?? 0)
            + (preEscMask?.nbytes ?? 0) + escapes.nbytes + rowOffsets.nbytes
    }

    private init(
        rows: Int, columns: Int, base: Int,
        packed: MLXArray, packedTile: MLXArray? = nil,
        packedPreTile: MLXArray? = nil, preEscMask: MLXArray? = nil,
        preTileSizes: [Int] = [], preTileSK: Int = 0, preTileCount: Int = 0,
        escapes: MLXArray, rowOffsets: MLXArray
    ) {
        self.rows = rows
        self.columns = columns
        self.base = base
        self.packed = packed
        self.packedTile = packedTile
        self.packedPreTile = packedPreTile
        self.preEscMask = preEscMask
        self.hasExponentRecords = (preEscMask?.ndim ?? 0) >= 3
        self.hasCompactPlanes = preEscMask?.ndim == 4
        self.preTileSizes = preTileSizes
        self.preTileSK = preTileSK
        self.preTileCount = preTileCount
        self.escapes = escapes
        self.rowOffsets = rowOffsets
    }

    public convenience init(_ weight: MLXArray) throws {
        try self.init(weight, buildTile: true, preSizes: nil)
    }

    convenience init(_ weight: MLXArray, buildTile: Bool, preSizes: [Int]? = nil) throws {
        guard weight.ndim == 2, weight.dtype == .bfloat16, weight.dim(1) % 32 == 0 else {
            throw Inkling2Bytes.Failure.unsupported("coded rows need bf16 [N, K], K % 32 == 0")
        }
        guard
            let built = Self.encodeBatch(
                [weight], buildTileMask: [buildTile], preSizesList: [preSizes])[0]
        else {
            throw Inkling2Bytes.Failure.notExact("coded rows [\(weight.dim(0)), \(weight.dim(1))]")
        }
        self.init(
            rows: built.rows, columns: built.columns, base: built.base,
            packed: built.packed, packedTile: built.packedTile,
            packedPreTile: built.packedPreTile, preEscMask: built.preEscMask,
            preTileSizes: built.preTileSizes, preTileSK: built.preTileSK,
            preTileCount: built.preTileCount,
            escapes: built.escapes, rowOffsets: built.rowOffsets)
    }

    private static func bestExponentBase(_ histHost: [UInt32]) -> Int {
        let width = 15
        var bestBase = 0
        var bestCount: UInt64 = 0
        var inWindow: UInt64 = 0
        for e in 0 ..< 255 {
            inWindow += UInt64(histHost[e])
            if e >= width { inWindow -= UInt64(histHost[e - width]) }
            if e >= width - 1, inWindow >= bestCount {
                bestCount = inWindow
                bestBase = e - width + 1
            }
        }
        return bestBase
    }

    private static func makeParams(n: Int, k: Int, base: Int) -> MLXArray {
        MLXArray([UInt32(n), UInt32(k), UInt32(base), 0, 0, 0, 0, 0], [8])
    }

    /// Encodes and bit-verifies a batch of BF16 `[N, K]` matrices on the GPU using zero-template
    /// Metal kernels and 3 batched syncs per chunk (12 matrices per chunk to bound temp memory).
    fileprivate static func encodeBatch(
        _ weights: [MLXArray], buildTileMask: [Bool]? = nil, preSizesList: [[Int]?]? = nil
    ) -> [Inkling2BytesRows?] {
        var results = [Inkling2BytesRows?](repeating: nil, count: weights.count)
        let chunkSize = 12
        var start = 0
        while start < weights.count {
            let end = min(start + chunkSize, weights.count)
            struct Item {
                let index: Int
                let n: Int
                let k: Int
                let w16: MLXArray
                let hist: MLXArray
            }
            var items: [Item] = []
            items.reserveCapacity(end - start)
            for idx in start ..< end {
                let w = weights[idx]
                guard w.ndim == 2, w.dtype == .bfloat16, w.dim(1) % 32 == 0 else { continue }
                let (n, k) = (w.dim(0), w.dim(1))
                let w16 = w.view(dtype: .uint16)
                let prm0 = makeParams(n: n, k: k, base: 0)
                let histGroups = max(1, min(256, (n * (k / 8) + 255) / 256))
                let hist = encodeHistKernel(
                    [w16, prm0],
                    grid: (histGroups * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[256]], outputDTypes: [.uint32], initValue: 0)[0]
                items.append(Item(index: idx, n: n, k: k, w16: w16, hist: hist))
            }
            if items.isEmpty {
                start = end
                continue
            }

            // Pass 1: evaluate all histograms in the chunk and choose each matrix's base.
            eval(items.map(\.hist))
            struct PackedItem {
                let item: Item
                let base: Int
                let prm: MLXArray
                let packed: MLXArray
                let counts: MLXArray
            }
            var packedItems: [PackedItem] = []
            packedItems.reserveCapacity(items.count)
            for item in items {
                let base = bestExponentBase(item.hist.asArray(UInt32.self))
                let prm = makeParams(n: item.n, k: item.k, base: base)
                let rowGroups = (item.n + 7) / 8
                let out = encodePackCountKernel(
                    [item.w16, prm],
                    grid: (rowGroups * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[item.n, (item.k / 32) * 12], [item.n]],
                    outputDTypes: [.uint32, .uint32])
                packedItems.append(
                    PackedItem(item: item, base: base, prm: prm, packed: out[0], counts: out[1]))
            }

            // Pass 2: evaluate per-row escape counts + packed data, then build prefix sums.
            eval(packedItems.map(\.counts))
            struct FinalItem {
                let packedItem: PackedItem
                let packedTile: MLXArray?
                let tileMM: MLXArray?
                let packedPreTile: MLXArray?
                let preEscMask: MLXArray?
                let preTileMM: MLXArray?
                let preSizes: [Int]
                let preSK: Int
                let preTiles: Int
                let escapes: MLXArray
                let rowOffsets: MLXArray
                let ok: MLXArray
            }
            var finalItems: [FinalItem] = []
            finalItems.reserveCapacity(packedItems.count)
            var toEval: [MLXArray] = []
            toEval.reserveCapacity(packedItems.count * 7)
            for p in packedItems {
                let countsHost = p.counts.asArray(UInt32.self)
                let n = p.item.n
                let k = p.item.k
                var offsets = [UInt32](repeating: 0, count: max(8, n + 1))
                var totalEscapes: UInt32 = 0
                for r in 0 ..< n {
                    offsets[r] = totalEscapes
                    totalEscapes += countsHost[r]
                }
                for r in n ..< offsets.count { offsets[r] = totalEscapes }
                let rowOffsets = MLXArray(offsets, [offsets.count])
                let escapes: MLXArray
                if totalEscapes == 0 {
                    escapes = MLXArray([UInt32](repeating: 0, count: 8), [8])
                } else {
                    let rowGroups = (n + 7) / 8
                    let escSize = max(8, Int(totalEscapes))
                    escapes = encodeEscapesKernel(
                        [p.item.w16, rowOffsets, p.prm],
                        grid: (rowGroups * 256, 1, 1), threadGroup: (256, 1, 1),
                        outputShapes: [[escSize]], outputDTypes: [.uint32], initValue: 0)[0]
                }
                let decoded = decodeKernel(
                    [p.packed, escapes, rowOffsets, p.prm],
                    grid: ((n * (k / 8) + 255) / 256 * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[n, k]], outputDTypes: [.uint16])[0]
                let ok = all(decoded .== p.item.w16)
                var packedTile: MLXArray? = nil
                var tileMM: MLXArray? = nil
                var packedPreTile: MLXArray? = nil
                var preEscMask: MLXArray? = nil
                var preTileMM: MLXArray? = nil
                var preSizes: [Int] = []
                var preSK = 0
                var preTiles = 0
                let wantTile = buildTileMask?[p.item.index] ?? true
                let sk = Inkling2Kernels.segmentedSplitK(k, outputs: n)
                if let sizes = preSizesList?[p.item.index],
                    Inkling2BytesProjection.segPreEnabled,
                    Inkling2BytesProjection.tileEnabled,
                    n >= 2048, sizes.reduce(0, +) == n,
                    sizes.allSatisfy({ $0 >= 8 && $0 % 8 == 0 }),
                    k / 32 <= sk * 32
                {
                    let built = buildPreTile2GPU(
                        packed: p.packed, w16: p.item.w16, base: p.base, k: k, sk: sk, sizes: sizes)
                    packedPreTile = built.tiled
                    preEscMask = built.escMask
                    preTileMM = built.mismatches
                    preSizes = sizes
                    preSK = sk
                    preTiles = built.numTiles
                    toEval.append(built.tiled)
                    toEval.append(built.escMask)
                    toEval.append(built.mismatches)
                } else if wantTile && Inkling2BytesProjection.tileEnabled && n >= 4096 && n % 8 == 0
                {
                    let nsb = k / 32
                    let totalSteps = (n / 8) * nsb
                    let tileGrid = ((totalSteps * 32 + 255) / 256) * 256
                    let pt = repackTileKernel(
                        [p.packed, p.prm],
                        grid: (tileGrid, 1, 1), threadGroup: (256, 1, 1),
                        outputShapes: [[n / 8, nsb, 96]], outputDTypes: [.uint32])[0]
                    let tmm = verifyTileKernel(
                        [pt, p.packed, p.prm],
                        grid: (tileGrid, 1, 1), threadGroup: (256, 1, 1),
                        outputShapes: [[1]], outputDTypes: [.uint32], initValue: 0)[0]
                    packedTile = pt
                    tileMM = tmm
                    toEval.append(pt)
                    toEval.append(tmm)
                }
                finalItems.append(
                    FinalItem(
                        packedItem: p, packedTile: packedTile, tileMM: tileMM,
                        packedPreTile: packedPreTile, preEscMask: preEscMask,
                        preTileMM: preTileMM, preSizes: preSizes, preSK: preSK, preTiles: preTiles,
                        escapes: escapes, rowOffsets: rowOffsets, ok: ok))
                toEval.append(p.packed)
                toEval.append(escapes)
                toEval.append(rowOffsets)
                toEval.append(ok)
            }

            // Pass 3: evaluate escapes, bit-exact verification booleans, and materialize storage.
            eval(toEval)
            for f in finalItems {
                if f.ok.item(Bool.self) {
                    let verifiedTile = (f.tileMM?.item(UInt32.self) == 0) ? f.packedTile : nil
                    let preOK = (f.preTileMM?.item(UInt32.self) == 0)
                    results[f.packedItem.item.index] = Inkling2BytesRows(
                        rows: f.packedItem.item.n, columns: f.packedItem.item.k,
                        base: f.packedItem.base, packed: f.packedItem.packed,
                        packedTile: verifiedTile,
                        packedPreTile: preOK ? f.packedPreTile : nil,
                        preEscMask: preOK ? f.preEscMask : nil,
                        preTileSizes: preOK ? f.preSizes : [],
                        preTileSK: preOK ? f.preSK : 0,
                        preTileCount: preOK ? f.preTiles : 0,
                        escapes: f.escapes, rowOffsets: f.rowOffsets)
                }
            }
            start = end
        }
        return results
    }

    private static let encodeHistKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_rows_hist",
        inputNames: ["w", "prm"],
        outputNames: ["hist"],
        source: """
            threadgroup atomic_uint localHist[256];
            const uint tid = thread_index_in_threadgroup;
            atomic_store_explicit(&localHist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint n = prm[0];
            const uint k = prm[1];
            const size_t totalChunks = size_t(n) * size_t(k >> 3);
            const size_t stride = size_t(threads_per_grid.x);
            const device uint4* wp = (const device uint4*)w;
            for (size_t idx = size_t(thread_position_in_grid.x); idx < totalChunks; idx += stride) {
                const uint4 v = wp[idx];
                atomic_fetch_add_explicit(&localHist[(v.x >> 7) & 0xFFu], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&localHist[(v.x >> 23) & 0xFFu], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&localHist[(v.y >> 7) & 0xFFu], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&localHist[(v.y >> 23) & 0xFFu], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&localHist[(v.z >> 7) & 0xFFu], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&localHist[(v.z >> 23) & 0xFFu], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&localHist[(v.w >> 7) & 0xFFu], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&localHist[(v.w >> 23) & 0xFFu], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint c = atomic_load_explicit(&localHist[tid], memory_order_relaxed);
            if (c != 0u) {
                atomic_fetch_add_explicit((device atomic_uint*)(hist + tid), c, memory_order_relaxed);
            }
            """)

    private static let encodePackCountKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_rows_pack",
        inputNames: ["w", "prm"],
        outputNames: ["packed", "counts"],
        source: """
            const uint n = prm[0];
            const uint row = threadgroup_position_in_grid.x * 8u + simdgroup_index_in_threadgroup;
            if (row >= n) {
                return;
            }
            const uint k = prm[1];
            const int baseVal = int(prm[2]);
            const uint chunksPerRow = k >> 3;
            const uint sbPerRow = k >> 5;
            const uint lane = thread_index_in_simdgroup;
            const device uint4* wrow = (const device uint4*)(w + size_t(row) * k);
            device uint* pRow = packed + size_t(row) * sbPerRow * 12u;
            uint rowEsc = 0u;
            for (uint chunk = lane; chunk < chunksPerRow; chunk += 32u) {
                const uint4 v = wrow[chunk];
                const uint ws[8] = {
                    v.x & 0xFFFFu, v.x >> 16, v.y & 0xFFFFu, v.y >> 16,
                    v.z & 0xFFFFu, v.z >> 16, v.w & 0xFFFFu, v.w >> 16,
                };
                uint b[8];
                uint code[8];
                #pragma unroll
                for (int t = 0; t < 8; t++) {
                    const uint wt = ws[t];
                    const uint e = (wt >> 7) & 0xFFu;
                    b[t] = ((wt >> 8) & 0x80u) | (wt & 0x7Fu);
                    const int diff = int(e) - baseVal;
                    const uint c = (diff < 0 || diff >= 15) ? 15u : uint(diff);
                    code[t] = c;
                    if (c == 15u) {
                        rowEsc++;
                    }
                }
                // Pre-swizzled byte & nibble layout for branchless 32-op 8-weight BF16 decode:
                // smLo = [b3, b1, b2, b0], smHi = [b7, b5, b6, b4],
                // cd   = [c7, c5, c3, c1, c6, c4, c2, c0].
                const uint smLo = b[0] | (b[2] << 8) | (b[1] << 16) | (b[3] << 24);
                const uint smHi = b[4] | (b[6] << 8) | (b[5] << 16) | (b[7] << 24);
                const uint cd = code[0] | (code[2] << 4) | (code[4] << 8) | (code[6] << 12)
                    | (code[1] << 16) | (code[3] << 20) | (code[5] << 24) | (code[7] << 28);
                const uint sb = chunk >> 2;
                const uint sub = chunk & 3u;
                device uint* p = pRow + sb * 12u;
                *((device uint2*)(p + sub * 2u)) = uint2(smLo, smHi);
                p[8u + sub] = cd;
            }
            const uint total = simd_sum(rowEsc);
            if (lane == 0u) {
                counts[row] = total;
            }
            """)

    private static let encodeEscapesKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_rows_escapes",
        inputNames: ["w", "offs", "prm"],
        outputNames: ["esc"],
        source: """
            const uint n = prm[0];
            const uint row = threadgroup_position_in_grid.x * 8u + simdgroup_index_in_threadgroup;
            if (row >= n) {
                return;
            }
            const uint off0 = offs[row];
            const uint off1 = offs[row + 1u];
            if (off0 == off1) {
                return;
            }
            const uint k = prm[1];
            const int baseVal = int(prm[2]);
            const uint chunksPerRow = k >> 3;
            const uint lane = thread_index_in_simdgroup;
            const device uint4* wrow = (const device uint4*)(w + size_t(row) * k);
            uint cursor = off0;
            for (uint baseChunk = 0u; baseChunk < chunksPerRow; baseChunk += 32u) {
                const uint chunk = baseChunk + lane;
                uint localCount = 0u;
                uint localEsc[8];
                if (chunk < chunksPerRow) {
                    const uint4 v = wrow[chunk];
                    const uint ws[8] = {
                        v.x & 0xFFFFu, v.x >> 16, v.y & 0xFFFFu, v.y >> 16,
                        v.z & 0xFFFFu, v.z >> 16, v.w & 0xFFFFu, v.w >> 16,
                    };
                    const uint k0 = chunk * 8u;
                    #pragma unroll
                    for (int t = 0; t < 8; t++) {
                        const uint e = (ws[t] >> 7) & 0xFFu;
                        const int diff = int(e) - baseVal;
                        if (diff < 0 || diff >= 15) {
                            localEsc[localCount++] = ((k0 + uint(t)) << 8) | e;
                        }
                    }
                }
                const uint prefix = simd_prefix_exclusive_sum(localCount);
                const uint stepTotal = simd_sum(localCount);
                for (uint i = 0u; i < localCount; i++) {
                    esc[cursor + prefix + i] = localEsc[i];
                }
                cursor += stepTotal;
            }
            """)

    static let codecHelpers: String =
        "\n#define INK2_QKV_Q67_ROT \(Inkling2BytesProjection.qkvQ67RotEnabled ? 1 : 0)\n" + """

            // Exponent of row `row`, column `col` from its sorted escape list.
            inline uint bytes_escape(
                const device uint* esc, const device uint* offs, uint row, uint col) {
                uint lo = offs[row];
                uint hi = offs[row + 1];
                while (lo + 1 < hi) {
                    const uint mid = (lo + hi) / 2;
                    if ((esc[mid] >> 8) <= col) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                return esc[lo] & 0xFFu;
            }

            // Fast-path decode of eight pre-swizzled non-escaped BF16 weights into four packed uints.
            inline uint4 bytes_k4_decode8_fast_u4(uint2 s, uint c, uint baseVal) {
                const uint b2 = (baseVal * 0x10001u) << 7;
                const uint p01 = ((s.x << 8) & 0x80008000u) | (s.x & 0x007F007Fu)
                    | (((c & 0x000F000Fu) << 7) + b2);
                const uint p23 = (s.x & 0x80008000u) | ((s.x >> 8) & 0x007F007Fu)
                    | (((c & 0x00F000F0u) << 3) + b2);
                const uint p45 = ((s.y << 8) & 0x80008000u) | (s.y & 0x007F007Fu)
                    | (((c & 0x0F000F00u) >> 1) + b2);
                const uint p67 = (s.y & 0x80008000u) | ((s.y >> 8) & 0x007F007Fu)
                    | (((c & 0xF000F000u) >> 5) + b2);
                return uint4(p01, p23, p45, p67);
            }

            inline uint bytes_escape_mask(uint c) {
                return (((c & 0x77777777u) + 0x11111111u) & c) & 0x88888888u;
            }
            inline uint4 bytes_k4_decode8_u4(
                uint2 s, uint c, const device uint* esc, const device uint* offs,
                uint row, int k0, uint baseVal) {
                uint4 wp = bytes_k4_decode8_fast_u4(s, c, baseVal);
                uint m = bytes_escape_mask(c);
                if (__builtin_expect(m != 0u, 0)) {
                    do {
                        const uint bit = ctz(m); m &= m - 1u;
                        const uint cpos = bit >> 2, t = ((cpos & 3u) << 1) | (cpos >> 2);
                        const uint e = bytes_escape(esc, offs, row, uint(k0 + int(t)));
                        const uint p = t >> 1, sh = (t & 1u) << 4;
                        const uint lm = ~(0x7F80u << sh), lv = (e << 7) << sh;
                        if (p == 0u) wp.x = (wp.x & lm) | lv;
                        else if (p == 1u) wp.y = (wp.y & lm) | lv;
                        else if (p == 2u) wp.z = (wp.z & lm) | lv;
                        else wp.w = (wp.w & lm) | lv;
                    } while (m != 0u);
                }
                return wp;
            }
            inline ushort bytes_shuf_lane(uint baseLane, int r) {
                return ushort(baseLane | uint(r & 1) | (uint(r & 2) << 2));
            }
            inline void bytes_mma_1pair(
                thread simdgroup_float8x8& acc, uint p, bfloat u, bfloat v) {
                const bfloat2 q = as_type<bfloat2>(p);
                simdgroup_matrix<bfloat, 8, 8> A, B;
                A.thread_elements()[0] = q.x; A.thread_elements()[1] = q.y;
                B.thread_elements()[0] = u;   B.thread_elements()[1] = v;
                simdgroup_multiply_accumulate(acc, A, B, acc);
            }
            // Convergent low-GPR 8-weight BF16 decode + 4x 8x8x8 MMA: simd_any keeps all
            // 32 lanes convergent across every MMA while avoiding a live uint4 wp vector on
            // the 97%+ non-escape fast path (compact code, <=50 GPR g17s / <=42 GPR g15d).
            inline void bytes_decode_mma_4x_bf16(
                thread simdgroup_float8x8& acc, uint2 s, uint c,
                const device uint* esc, const device uint* offs,
                uint row, int k0, uint baseVal, bfloat4 ub, bfloat4 vb) {
                const uint m = bytes_escape_mask(c);
                if (__builtin_expect(!simd_any(m != 0u), 1)) {
                    const uint b2 = (baseVal * 0x10001u) << 7;
                    bytes_mma_1pair(acc, ((s.x << 8) & 0x80008000u) | (s.x & 0x007F007Fu) | (((c & 0x000F000Fu) << 7) + b2), ub.x, vb.x);
                    bytes_mma_1pair(acc, (s.x & 0x80008000u) | ((s.x >> 8) & 0x007F007Fu) | (((c & 0x00F000F0u) << 3) + b2), ub.y, vb.y);
                    bytes_mma_1pair(acc, ((s.y << 8) & 0x80008000u) | (s.y & 0x007F007Fu) | (((c & 0x0F000F00u) >> 1) + b2), ub.z, vb.z);
                    bytes_mma_1pair(acc, (s.y & 0x80008000u) | ((s.y >> 8) & 0x007F007Fu) | (((c & 0xF000F000u) >> 5) + b2), ub.w, vb.w);
                } else {
                    const uint4 wp = bytes_k4_decode8_u4(s, c, esc, offs, row, k0, baseVal);
                    bytes_mma_1pair(acc, wp.x, ub.x, vb.x);
                    bytes_mma_1pair(acc, wp.y, ub.y, vb.y);
                    bytes_mma_1pair(acc, wp.z, ub.z, vb.z);
                    bytes_mma_1pair(acc, wp.w, ub.w, vb.w);
                }
            }
            // Paired 2-row convergent decode + interleaved MMA (1 simd_any instead of 2, 2x MMA ILP).
            inline void bytes_decode_mma_2x4_bf16(
                thread simdgroup_float8x8& acc0, thread simdgroup_float8x8& acc1,
                uint2 s0, uint c0, uint2 s1, uint c1,
                const device uint* esc, const device uint* offs,
                uint row0, uint row1, int k0, uint baseVal, bfloat4 ub, bfloat4 vb) {
                const uint mAny = bytes_escape_mask(c0) | bytes_escape_mask(c1);
                if (__builtin_expect(!simd_any(mAny != 0u), 1)) {
                    const uint b2 = (baseVal * 0x10001u) << 7;
                    bytes_mma_1pair(acc0, ((s0.x << 8) & 0x80008000u) | (s0.x & 0x007F007Fu) | (((c0 & 0x000F000Fu) << 7) + b2), ub.x, vb.x);
                    bytes_mma_1pair(acc1, ((s1.x << 8) & 0x80008000u) | (s1.x & 0x007F007Fu) | (((c1 & 0x000F000Fu) << 7) + b2), ub.x, vb.x);
                    bytes_mma_1pair(acc0, (s0.x & 0x80008000u) | ((s0.x >> 8) & 0x007F007Fu) | (((c0 & 0x00F000F0u) << 3) + b2), ub.y, vb.y);
                    bytes_mma_1pair(acc1, (s1.x & 0x80008000u) | ((s1.x >> 8) & 0x007F007Fu) | (((c1 & 0x00F000F0u) << 3) + b2), ub.y, vb.y);
                    bytes_mma_1pair(acc0, ((s0.y << 8) & 0x80008000u) | (s0.y & 0x007F007Fu) | (((c0 & 0x0F000F00u) >> 1) + b2), ub.z, vb.z);
                    bytes_mma_1pair(acc1, ((s1.y << 8) & 0x80008000u) | (s1.y & 0x007F007Fu) | (((c1 & 0x0F000F00u) >> 1) + b2), ub.z, vb.z);
                    bytes_mma_1pair(acc0, (s0.y & 0x80008000u) | ((s0.y >> 8) & 0x007F007Fu) | (((c0 & 0xF000F000u) >> 5) + b2), ub.w, vb.w);
                    bytes_mma_1pair(acc1, (s1.y & 0x80008000u) | ((s1.y >> 8) & 0x007F007Fu) | (((c1 & 0xF000F000u) >> 5) + b2), ub.w, vb.w);
                } else {
                    {
                        const uint4 wp0 = bytes_k4_decode8_u4(s0, c0, esc, offs, row0, k0, baseVal);
                        bytes_mma_1pair(acc0, wp0.x, ub.x, vb.x); bytes_mma_1pair(acc0, wp0.y, ub.y, vb.y);
                        bytes_mma_1pair(acc0, wp0.z, ub.z, vb.z); bytes_mma_1pair(acc0, wp0.w, ub.w, vb.w);
                    }
                    {
                        const uint4 wp1 = bytes_k4_decode8_u4(s1, c1, esc, offs, row1, k0, baseVal);
                        bytes_mma_1pair(acc1, wp1.x, ub.x, vb.x); bytes_mma_1pair(acc1, wp1.y, ub.y, vb.y);
                        bytes_mma_1pair(acc1, wp1.z, ub.z, vb.z); bytes_mma_1pair(acc1, wp1.w, ub.w, vb.w);
                    }
                }
            }
            inline uint bytes_pre_q67(uint u0, uint u1, uint u2) {
            #if INK2_QKV_Q67_ROT
                return ((u0 & 0x78007800u) >> 4) | ((u1 & 0x78007800u) >> 8)
                    | rotate(u2 & 0x78007800u, 4u);
            #else
                return ((u0 & 0x78007800u) >> 4) | ((u1 & 0x78007800u) >> 8)
                    | ((u2 & 0x40004000u) << 1) | ((u2 & 0x38003800u) >> 11);
            #endif
            }
            // The four-word record holds two flags for each split step and 12 exact bytes.
            // A common exponent can be zero. The separate flag distinguishes it from no hint.
            inline uint bytes_cached_exp(uint4 record, uint j) {
                const uint group = j < 4u ? record.y : (j < 8u ? record.z : record.w);
                return (group >> (8u * (j & 3u))) & 255u;
            }
            template <bool CacheExp>
            inline void bytes_pre_mma_esc_row(
                thread simdgroup_float8x8& acc, uint u0, uint u1, uint u2, uint b2,
                const device uint* esc, const device uint* offs, uint row, uint k0, bfloat4 ub, bfloat4 vb, uint hint) {
                const uint q0 = u0 & 0x87FF87FFu, q1 = u1 & 0x87FF87FFu, q2 = u2 & 0x87FF87FFu, q3 = bytes_pre_q67(u0, u1, u2);
                uint p0 = q0 + b2, p1 = q1 + b2, p2 = q2 + b2, p3 = q3 + b2;
                uint m = ((q0 & 0x0780u) == 0x0780u ? 1u : 0u) | ((q0 & 0x07800000u) == 0x07800000u ? 2u : 0u)
                    | ((q1 & 0x0780u) == 0x0780u ? 4u : 0u) | ((q1 & 0x07800000u) == 0x07800000u ? 8u : 0u)
                    | ((q2 & 0x0780u) == 0x0780u ? 16u : 0u) | ((q2 & 0x07800000u) == 0x07800000u ? 32u : 0u)
                    | ((q3 & 0x0780u) == 0x0780u ? 64u : 0u) | ((q3 & 0x07800000u) == 0x07800000u ? 128u : 0u);
                if (__builtin_expect(m != 0u, 0)) {
                    do {
                        const uint t = ctz(m); m &= m - 1u;
                        const uint e = (CacheExp && hint < 256u) ? hint : bytes_escape(esc, offs, row, k0 + t);
                        const uint p = t >> 1, sh = (t & 1u) << 4;
                        const uint lm = ~(0x7F80u << sh), lv = (e << 7) << sh;
                        if (p == 0u) p0 = (p0 & lm) | lv; else if (p == 1u) p1 = (p1 & lm) | lv;
                        else if (p == 2u) p2 = (p2 & lm) | lv; else p3 = (p3 & lm) | lv;
                    } while (m != 0u);
                }
                bytes_mma_1pair(acc, p0, ub.x, vb.x); bytes_mma_1pair(acc, p1, ub.y, vb.y);
                bytes_mma_1pair(acc, p2, ub.z, vb.z); bytes_mma_1pair(acc, p3, ub.w, vb.w);
            }
            template <bool CacheExp, int SplitCount>
            inline void bytes_pre_mma_2x(
                thread simdgroup_float8x8& a0, thread simdgroup_float8x8& a1,
                uint4 wA, uint2 wB, uint stepFlags, const device uint* esc, const device uint* offs,
                uint row0, uint d1, uint k0, uint b2, bfloat4 ub, bfloat4 vb, uint4 record, uint s) {
                if (__builtin_expect((stepFlags & 1u) == 0u, 1)) {
                    bytes_mma_1pair(a0, (wA.x & 0x87FF87FFu) + b2, ub.x, vb.x);
                    bytes_mma_1pair(a1, (wA.w & 0x87FF87FFu) + b2, ub.x, vb.x);
                    bytes_mma_1pair(a0, (wA.y & 0x87FF87FFu) + b2, ub.y, vb.y);
                    bytes_mma_1pair(a1, (wB.x & 0x87FF87FFu) + b2, ub.y, vb.y);
                    bytes_mma_1pair(a0, (wA.z & 0x87FF87FFu) + b2, ub.z, vb.z);
                    bytes_mma_1pair(a1, (wB.y & 0x87FF87FFu) + b2, ub.z, vb.z);
                    bytes_mma_1pair(a0, bytes_pre_q67(wA.x, wA.y, wA.z) + b2, ub.w, vb.w);
                    bytes_mma_1pair(a1, bytes_pre_q67(wA.w, wB.x, wB.y) + b2, ub.w, vb.w);
                } else {
                    // Both flag streams advance together with the original right shift.
                    uint hint = 256u;
                    if constexpr (CacheExp) {
                        if (stepFlags & 0x10000u) hint = bytes_cached_exp(record, s / uint(SplitCount));
                    }
                    bytes_pre_mma_esc_row<CacheExp>(a0, wA.x, wA.y, wA.z, b2, esc, offs, row0, k0, ub, vb, hint);
                    bytes_pre_mma_esc_row<CacheExp>(a1, wA.w, wB.x, wB.y, b2, esc, offs, row0 + d1, k0, ub, vb, hint);
                }
            }
            // These are temporary byte planes of the verified 12-bit cache.
            // No rounding or floating-point arithmetic is used for reconstruction.
            struct bytes_cp_data { uint4 x; uint2 y; uint mask; };
            template <bool Compact, int Blocks>
            inline bytes_cp_data bytes_cp_load(
                const device uint* tileBase, uint s, uint lane, uint em, uint start) {
                bytes_cp_data result;
                if constexpr (Compact) {
                    const device uint* ax = tileBase + s * 184u;
                    const device uint* bx = ax + 128u;
                    const device uint* cx = ax + 160u;
                    const device uint* mx = ax + 176u;
                    result.x = ((const device uint4*)ax)[lane];
                    result.y.x = bx[lane];
                    result.y.y = uint(((const device ushort*)cx)[lane]);
                    uint folded = uint(((const device uchar*)mx)[lane]);
                    if (em & 0x1000u) {
                        const uint item = start + popcount(em >> 12u) - 1u;
                        const device uint* tail = tileBase + Blocks * 184u + item * 8u;
                        folded |= uint(((const device uchar*)tail)[lane]) << 8u;
                    } else {
                        folded = folded == 15u ? 0u : (1u << (folded & 15u)) | (1u << (folded >> 4u));
                    }
                    result.mask = (folded & 255u) | ((folded & 0xff00u) << 8u);
                } else {
                    const device uint* at = tileBase + s * 192u;
                    result.x = ((const device uint4*)at)[lane];
                    result.y = ((const device uint2*)(at + 128u))[lane];
                    result.mask = 0u;
                }
                return result;
            }
            inline uint bytes_cp_select(uint mask, uint p) {
                return ((mask >> p) & 0x10001u) << 10u;
            }
            inline uint bytes_cp_restore(uint r, uint m, uint p) {
                return ((r | bytes_cp_select(m, p)) + 0x03800380u) & 0x87ff87ffu;
            }
            inline void bytes_cp_parts(bytes_cp_data blob, thread uint4& first, thread uint4& second) {
                const uint4 a = blob.x;
                const uint b = blob.y.x, c = blob.y.y;
                const uint tail = (c & 255u) | ((c & 0xff00u) << 8u);
                first = a & uint4(0x83ff83ffu);
                second.x = b & 0x83ff83ffu;
                second.y = ((a.x & 0x7c007c00u) >> 5) | ((a.y & 0x7c007c00u) >> 10) | ((tail & 0x00200020u) << 10);
                second.z = ((a.z & 0x7c007c00u) >> 5) | ((a.w & 0x7c007c00u) >> 10) | ((tail & 0x00400040u) << 9);
                second.w = ((b & 0x7c007c00u) >> 5) | (tail & 0x001f001fu) | ((tail & 0x00800080u) << 8);
            }
            inline void bytes_cp_mma_esc(
                thread simdgroup_float8x8& acc, uint4 q, uint b2,
                const device uint* esc, const device uint* offs, uint row, uint k0, bfloat4 ub, bfloat4 vb, uint hint) {
                const uint q0 = q.x, q1 = q.y, q2 = q.z, q3 = q.w;
                uint p0 = q0 + b2, p1 = q1 + b2, p2 = q2 + b2, p3 = q3 + b2;
                uint m = ((q0 & 0x0780u) == 0x0780u ? 1u : 0u) | ((q0 & 0x07800000u) == 0x07800000u ? 2u : 0u)
                    | ((q1 & 0x0780u) == 0x0780u ? 4u : 0u) | ((q1 & 0x07800000u) == 0x07800000u ? 8u : 0u)
                    | ((q2 & 0x0780u) == 0x0780u ? 16u : 0u) | ((q2 & 0x07800000u) == 0x07800000u ? 32u : 0u)
                    | ((q3 & 0x0780u) == 0x0780u ? 64u : 0u) | ((q3 & 0x07800000u) == 0x07800000u ? 128u : 0u);
                if (__builtin_expect(m != 0u, 0)) {
                    do {
                        const uint t = ctz(m); m &= m - 1u;
                        const uint e = hint < 256u ? hint : bytes_escape(esc, offs, row, k0 + t);
                        const uint p = t >> 1, sh = (t & 1u) << 4;
                        const uint lm = ~(0x7F80u << sh), lv = (e << 7) << sh;
                        if (p == 0u) p0 = (p0 & lm) | lv; else if (p == 1u) p1 = (p1 & lm) | lv;
                        else if (p == 2u) p2 = (p2 & lm) | lv; else p3 = (p3 & lm) | lv;
                    } while (m != 0u);
                }
                bytes_mma_1pair(acc, p0, ub.x, vb.x); bytes_mma_1pair(acc, p1, ub.y, vb.y);
                bytes_mma_1pair(acc, p2, ub.z, vb.z); bytes_mma_1pair(acc, p3, ub.w, vb.w);
            }
            inline void bytes_cp_mma(
                thread simdgroup_float8x8& a0, thread simdgroup_float8x8& a1,
                bytes_cp_data data, bool hasEsc, const device uint* esc, const device uint* offs,
                uint row0, uint d1, uint k0, uint b2, bfloat4 ub, bfloat4 vb, uint4 record, uint j) {
                uint4 x, y;
                bytes_cp_parts(data, x, y);
                const uint m = data.mask;
                if (__builtin_expect(!hasEsc, 1)) {
                    const uint above = b2 + 0x03800380u;
                    bytes_mma_1pair(a0, (x.x + above) - bytes_cp_select(m, 0u), ub.x, vb.x);
                    bytes_mma_1pair(a1, (y.x + above) - bytes_cp_select(m, 4u), ub.x, vb.x);
                    bytes_mma_1pair(a0, (x.y + above) - bytes_cp_select(m, 1u), ub.y, vb.y);
                    bytes_mma_1pair(a1, (y.y + above) - bytes_cp_select(m, 5u), ub.y, vb.y);
                    bytes_mma_1pair(a0, (x.z + above) - bytes_cp_select(m, 2u), ub.z, vb.z);
                    bytes_mma_1pair(a1, (y.z + above) - bytes_cp_select(m, 6u), ub.z, vb.z);
                    bytes_mma_1pair(a0, (x.w + above) - bytes_cp_select(m, 3u), ub.w, vb.w);
                    bytes_mma_1pair(a1, (y.w + above) - bytes_cp_select(m, 7u), ub.w, vb.w);
                } else {
                    const uint code = bytes_cached_exp(record, j);
                    const uint hint = code != 0u ? (code ^ ((b2 >> 7u) & 255u)) : 256u;
                    x.x = bytes_cp_restore(x.x, m, 0u);
                    x.y = bytes_cp_restore(x.y, m, 1u);
                    x.z = bytes_cp_restore(x.z, m, 2u);
                    x.w = bytes_cp_restore(x.w, m, 3u);
                    bytes_cp_mma_esc(a0, x, b2, esc, offs, row0, k0, ub, vb, hint);
                    y.x = bytes_cp_restore(y.x, m, 4u);
                    y.y = bytes_cp_restore(y.y, m, 5u);
                    y.z = bytes_cp_restore(y.z, m, 6u);
                    y.w = bytes_cp_restore(y.w, m, 7u);
                    bytes_cp_mma_esc(a1, y, b2, esc, offs, row0 + d1, k0, ub, vb, hint);
                }
            }
            inline void bytes_mma_4x_bf16(
                thread simdgroup_float8x8& acc, uint4 wp, bfloat4 ub, bfloat4 vb) {
                const bfloat2 q0 = as_type<bfloat2>(wp.x), q1 = as_type<bfloat2>(wp.y);
                const bfloat2 q2 = as_type<bfloat2>(wp.z), q3 = as_type<bfloat2>(wp.w);
                simdgroup_matrix<bfloat, 8, 8> A0, A1, A2, A3, B0, B1, B2, B3;
                A0.thread_elements()[0] = q0.x; A0.thread_elements()[1] = q0.y;
                A1.thread_elements()[0] = q1.x; A1.thread_elements()[1] = q1.y;
                A2.thread_elements()[0] = q2.x; A2.thread_elements()[1] = q2.y;
                A3.thread_elements()[0] = q3.x; A3.thread_elements()[1] = q3.y;
                B0.thread_elements()[0] = ub.x; B0.thread_elements()[1] = vb.x;
                B1.thread_elements()[0] = ub.y; B1.thread_elements()[1] = vb.y;
                B2.thread_elements()[0] = ub.z; B2.thread_elements()[1] = vb.z;
                B3.thread_elements()[0] = ub.w; B3.thread_elements()[1] = vb.w;
                simdgroup_multiply_accumulate(acc, A0, B0, acc);
                simdgroup_multiply_accumulate(acc, A1, B1, acc);
                simdgroup_multiply_accumulate(acc, A2, B2, acc);
                simdgroup_multiply_accumulate(acc, A3, B3, acc);
            }

            // 32-weight interleaved superblock (48 contiguous bytes = 3 x uint4 vs 64 B raw BF16).
            struct bytes_k4_sb {
                uint4 sm0;
                uint4 sm1;
                uint4 c4;
            };

            inline bytes_k4_sb bytes_k4_load_sb(const device uint* sbPtr) {
                const device uint4* p = (const device uint4*)sbPtr;
                bytes_k4_sb r;
                r.sm0 = p[0];
                r.sm1 = p[1];
                r.c4 = p[2];
                return r;
            }

            // Packed BF16 input loaders (4 x uint = 8 BF16 values -> half register footprint).
            struct bytes_xl_plain_bf16 {
                const device bfloat* xr;
                inline uint4 load8_u4(int k0) const {
                    return *((const device uint4*)(xr + k0));
                }
            };

            template <int XPAD>
            struct bytes_xl_staged_bf16 {
                const threadgroup bfloat* xs;
                inline uint4 load8_u4(int k0) const {
                    return *((const threadgroup uint4*)(xs + k0 + (k0 / 32) * XPAD));
                }
            };

            inline uint bytes_pack_bf16_pair(float a, float b) {
                return (as_type<uint>(a) >> 16) | (as_type<uint>(b) & 0xFFFF0000u);
            }

            // Two BF16-packed pairs multiplied and accumulated in exact k-slot order (even, odd).
            inline float bytes_fma_pair(uint wp, uint xp, float a) {
                a = fma(as_type<float>(wp << 16), as_type<float>(xp << 16), a);
                a = fma(as_type<float>(wp & 0xFFFF0000u), as_type<float>(xp & 0xFFFF0000u), a);
                return a;
            }

            // Split-K chain `ks` over a coded BF16 row using interleaved 48-byte superblocks.
            // Exact same superblocks, sub-blocks, and k-slot FMA order as `ink2_row_chain_x`.
            template <int K, int SK, int BASE, typename XL>
            inline float bytes_k4_chain_x(
                XL xl, const device uint* packed, const device uint* esc,
                const device uint* offs, uint row, int ks) {
                float a = 0.0f;
                if (ks >= K / 32) {
                    return a;
                }
                const device uint* sbPtr = packed + (size_t(row) * (K / 32) + ks) * 12;
                #pragma clang loop unroll(disable)
                for (int s = ks; s < K / 32; s += SK) {
                    const bytes_k4_sb cw = bytes_k4_load_sb(sbPtr);
                    const uint eAny = bytes_escape_mask(cw.c4.x) | bytes_escape_mask(cw.c4.y)
                        | bytes_escape_mask(cw.c4.z) | bytes_escape_mask(cw.c4.w);
                    uint4 wp0, wp1, wp2, wp3;
                    if (__builtin_expect(eAny == 0u, 1)) {
                        wp0 = bytes_k4_decode8_fast_u4(uint2(cw.sm0.x, cw.sm0.y), cw.c4.x, uint(BASE));
                        wp1 = bytes_k4_decode8_fast_u4(uint2(cw.sm0.z, cw.sm0.w), cw.c4.y, uint(BASE));
                        wp2 = bytes_k4_decode8_fast_u4(uint2(cw.sm1.x, cw.sm1.y), cw.c4.z, uint(BASE));
                        wp3 = bytes_k4_decode8_fast_u4(uint2(cw.sm1.z, cw.sm1.w), cw.c4.w, uint(BASE));
                    } else {
                        wp0 = bytes_k4_decode8_u4(
                            uint2(cw.sm0.x, cw.sm0.y), cw.c4.x, esc, offs, row, s * 32 + 0, uint(BASE));
                        wp1 = bytes_k4_decode8_u4(
                            uint2(cw.sm0.z, cw.sm0.w), cw.c4.y, esc, offs, row, s * 32 + 8, uint(BASE));
                        wp2 = bytes_k4_decode8_u4(
                            uint2(cw.sm1.x, cw.sm1.y), cw.c4.z, esc, offs, row, s * 32 + 16, uint(BASE));
                        wp3 = bytes_k4_decode8_u4(
                            uint2(cw.sm1.z, cw.sm1.w), cw.c4.w, esc, offs, row, s * 32 + 24, uint(BASE));
                    }
                    const uint4 xp0 = xl.load8_u4(s * 32 + 0);
                    const uint4 xp1 = xl.load8_u4(s * 32 + 8);
                    const uint4 xp2 = xl.load8_u4(s * 32 + 16);
                    const uint4 xp3 = xl.load8_u4(s * 32 + 24);
                    // Sub-block j = 0..3, k-slots c = 0..7 -> pairs (b=0..3, word=j).
                    a = bytes_fma_pair(wp0.x, xp0.x, a);
                    a = bytes_fma_pair(wp1.x, xp1.x, a);
                    a = bytes_fma_pair(wp2.x, xp2.x, a);
                    a = bytes_fma_pair(wp3.x, xp3.x, a);
                    a = bytes_fma_pair(wp0.y, xp0.y, a);
                    a = bytes_fma_pair(wp1.y, xp1.y, a);
                    a = bytes_fma_pair(wp2.y, xp2.y, a);
                    a = bytes_fma_pair(wp3.y, xp3.y, a);
                    a = bytes_fma_pair(wp0.z, xp0.z, a);
                    a = bytes_fma_pair(wp1.z, xp1.z, a);
                    a = bytes_fma_pair(wp2.z, xp2.z, a);
                    a = bytes_fma_pair(wp3.z, xp3.z, a);
                    a = bytes_fma_pair(wp0.w, xp0.w, a);
                    a = bytes_fma_pair(wp1.w, xp1.w, a);
                    a = bytes_fma_pair(wp2.w, xp2.w, a);
                    a = bytes_fma_pair(wp3.w, xp3.w, a);
                    sbPtr += SK * 12;
                }
                return a;
            }
            """

    static let header = Inkling2Kernels.header + codecHelpers

    static let transformedHeader =
        Inkling2Kernels.rowHeader + codecHelpers + """

            template <typename T, typename NWT>
            struct bytes_xl_tail {
                const device float* vals;
                const device NWT* nw;
                float scale;
                inline uint4 load8_u4(int k0) const {
                    const ink2_v8 v = ink2_load8<float>(vals + k0);
                    const ink2_v8 w = ink2_load8<NWT>(nw + k0);
                    return uint4(
                        bytes_pack_bf16_pair(
                            float(static_cast<T>(w.lo.x * (v.lo.x * scale))),
                            float(static_cast<T>(w.lo.y * (v.lo.y * scale)))),
                        bytes_pack_bf16_pair(
                            float(static_cast<T>(w.lo.z * (v.lo.z * scale))),
                            float(static_cast<T>(w.lo.w * (v.lo.w * scale)))),
                        bytes_pack_bf16_pair(
                            float(static_cast<T>(w.hi.x * (v.hi.x * scale))),
                            float(static_cast<T>(w.hi.y * (v.hi.y * scale)))),
                        bytes_pack_bf16_pair(
                            float(static_cast<T>(w.hi.z * (v.hi.z * scale))),
                            float(static_cast<T>(w.hi.w * (v.hi.w * scale)))));
                }
            };

            template <typename T, typename NWT, int XPAD>
            struct bytes_xl_maybe_staged_tail {
                const threadgroup bfloat* xs;
                const device float* vals;
                const device NWT* nw;
                float scale;
                bool useStage;
                inline uint4 load8_u4(int k0) const {
                    if (useStage) {
                        return *((const threadgroup uint4*)(xs + k0 + (k0 / 32) * XPAD));
                    }
                    return bytes_xl_tail<T, NWT>{vals, nw, scale}.load8_u4(k0);
                }
            };

            template <typename T>
            struct bytes_xl_gate {
                const device T* att;
                const device T* gate;
                inline uint4 load8_u4(int k0) const {
                    const ink2_v8 a = ink2_load8<T>(att + k0);
                    const ink2_v8 g = ink2_load8<T>(gate + k0);
                    return uint4(
                        bytes_pack_bf16_pair(
                            float(static_cast<T>(a.lo.x * ink2_sigmoid(g.lo.x))),
                            float(static_cast<T>(a.lo.y * ink2_sigmoid(g.lo.y)))),
                        bytes_pack_bf16_pair(
                            float(static_cast<T>(a.lo.z * ink2_sigmoid(g.lo.z))),
                            float(static_cast<T>(a.lo.w * ink2_sigmoid(g.lo.w)))),
                        bytes_pack_bf16_pair(
                            float(static_cast<T>(a.hi.x * ink2_sigmoid(g.hi.x))),
                            float(static_cast<T>(a.hi.y * ink2_sigmoid(g.hi.y)))),
                        bytes_pack_bf16_pair(
                            float(static_cast<T>(a.hi.z * ink2_sigmoid(g.hi.z))),
                            float(static_cast<T>(a.hi.w * ink2_sigmoid(g.hi.w)))));
                }
            };

            template <bool SHUF, bool PG = false>
            inline void bytes_load_og_bf16(
                const device bfloat* att, const device bfloat* prod,
                uint aBase, uint pBase, uint a0Base, uint a1Base, uint p0Base, uint p1Base,
                bool sameR, uint sh, uint src01, int s,
                thread bfloat4& ub, thread bfloat4& vb) {
                const uint kOff = uint(s) * 32u;
                if constexpr (SHUF) {
                    const bfloat4 ab = as_type<bfloat4>(ushort4((*((const device uint4*)(att + aBase + kOff))) >> sh));
                    if constexpr (PG) {
                        const uint2 g2 = as_type<uint2>(ab);
                        const ushort s0L = ushort(src01), s1L = ushort(src01 >> 16);
                        ub = as_type<bfloat4>(uint2(simd_shuffle(g2.x, s0L), simd_shuffle(g2.y, s0L)));
                        vb = as_type<bfloat4>(uint2(simd_shuffle(g2.x, s1L), simd_shuffle(g2.y, s1L)));
                        return;
                    }
                    const bfloat4 gb = as_type<bfloat4>(ushort4((*((const device uint4*)(prod + pBase + kOff))) >> sh));
                    const uint2 g2 = as_type<uint2>(bfloat4(
                        bfloat(float(ab.x) * ink2_sigmoid(float(gb.x))),
                        bfloat(float(ab.y) * ink2_sigmoid(float(gb.y))),
                        bfloat(float(ab.z) * ink2_sigmoid(float(gb.z))),
                        bfloat(float(ab.w) * ink2_sigmoid(float(gb.w)))));
                    const ushort s0L = ushort(src01), s1L = ushort(src01 >> 16);
                    ub = as_type<bfloat4>(uint2(simd_shuffle(g2.x, s0L), simd_shuffle(g2.y, s0L)));
                    vb = as_type<bfloat4>(uint2(simd_shuffle(g2.x, s1L), simd_shuffle(g2.y, s1L)));
                } else {
                    const bfloat4 a0 = as_type<bfloat4>(ushort4((*((const device uint4*)(att + a0Base + kOff))) >> sh));
                    if constexpr (PG) {
                        ub = a0;
                        vb = sameR ? a0 : as_type<bfloat4>(ushort4((*((const device uint4*)(att + a1Base + kOff))) >> sh));
                        return;
                    }
                    const bfloat4 g0 = as_type<bfloat4>(ushort4((*((const device uint4*)(prod + p0Base + kOff))) >> sh));
                    ub = bfloat4(
                        bfloat(float(a0.x) * ink2_sigmoid(float(g0.x))),
                        bfloat(float(a0.y) * ink2_sigmoid(float(g0.y))),
                        bfloat(float(a0.z) * ink2_sigmoid(float(g0.z))),
                        bfloat(float(a0.w) * ink2_sigmoid(float(g0.w))));
                    if (sameR) {
                        vb = ub;
                    } else {
                        const bfloat4 a1 = as_type<bfloat4>(ushort4((*((const device uint4*)(att + a1Base + kOff))) >> sh));
                        const bfloat4 g1 = as_type<bfloat4>(ushort4((*((const device uint4*)(prod + p1Base + kOff))) >> sh));
                        vb = bfloat4(
                            bfloat(float(a1.x) * ink2_sigmoid(float(g1.x))),
                            bfloat(float(a1.y) * ink2_sigmoid(float(g1.y))),
                            bfloat(float(a1.z) * ink2_sigmoid(float(g1.z))),
                            bfloat(float(a1.w) * ink2_sigmoid(float(g1.w))));
                    }
                }
            }
            """

    private static let decodeKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_rows_decode",
        inputNames: ["packed", "esc", "offs", "prm"],
        outputNames: ["out"],
        source: """
            const uint n = prm[0];
            const uint k = prm[1];
            const uint baseVal = prm[2];
            const uint chunksPerRow = k >> 3;
            const uint chunk = thread_position_in_grid.x;
            if (chunk >= n * chunksPerRow) {
                return;
            }
            const uint row = chunk / chunksPerRow;
            const uint cInRow = chunk % chunksPerRow;
            const uint sb = cInRow >> 2;
            const uint sub = cInRow & 3u;
            const uint sbPerRow = k >> 5;
            const device uint* p = packed + (size_t(row) * sbPerRow + sb) * 12u;
            const uint2 s = *((const device uint2*)(p + sub * 2u));
            const uint c = p[8u + sub];
            const uint4 dec = bytes_k4_decode8_u4(s, c, esc, offs, row, int(cInRow * 8u), baseVal);
            *((device uint4*)(out + size_t(row) * k + cInRow * 8u)) = dec;
            """,
        header: header)

    /// Lossless warp-tile repack of `packed` `[N, NSB*12]` -> `[N/8, NSB, 96]` uint32
    /// (6 exact 64B cache lines per 8-row warp superblock step: words 0..63 = uint2[32] sm,
    /// words 64..95 = uint[32] codes, indexed directly by `lane = thread_index_in_simdgroup`).
    private static let repackTileKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_rows_repack_tile",
        inputNames: ["packed", "prm"],
        outputNames: ["tiled"],
        source: """
            const uint n = prm[0];
            const uint nsb = prm[1] >> 5;
            const uint totalSteps = (n >> 3) * nsb;
            const uint gtid = thread_position_in_grid.x;
            const uint step = gtid >> 5;
            if (step >= totalSteps) return;
            const uint lane = gtid & 31u;
            const uint rb = step / nsb;
            const uint s = step % nsb;
            const uint qid = lane >> 2;
            const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
            const uint sub = ((qid & 2u) | (lane & 1u));
            const uint row = (rb << 3) + fm;
            const device uint* src = packed + (size_t(row) * nsb + s) * 12u;
            const uint2 s2 = *((const device uint2*)(src + sub * 2u));
            const uint cd = src[8u + sub];
            device uint* dst = tiled + size_t(step) * 96u;
            ((device uint2*)dst)[lane] = s2;
            dst[64u + lane] = cd;
            """)

    /// GPU bit-exact self-verification of `tiled` `[N/8, NSB, 96]` against `packed` `[N, NSB*12]`.
    private static let verifyTileKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_rows_verify_tile",
        inputNames: ["tiled", "packed", "prm"],
        outputNames: ["mismatches"],
        source: """
            const uint n = prm[0];
            const uint nsb = prm[1] >> 5;
            const uint totalSteps = (n >> 3) * nsb;
            const uint gtid = thread_position_in_grid.x;
            const uint step = gtid >> 5;
            if (step >= totalSteps) return;
            const uint lane = gtid & 31u;
            const uint rb = step / nsb;
            const uint s = step % nsb;
            const uint qid = lane >> 2;
            const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
            const uint sub = ((qid & 2u) | (lane & 1u));
            const uint row = (rb << 3) + fm;
            const device uint* src = packed + (size_t(row) * nsb + s) * 12u;
            const uint2 rs2 = *((const device uint2*)(src + sub * 2u));
            const uint rcd = src[8u + sub];
            const device uint* tp = tiled + size_t(step) * 96u;
            const uint2 ts2 = ((const device uint2*)tp)[lane];
            const uint tcd = tp[64u + lane];
            if (ts2.x != rs2.x || ts2.y != rs2.y || tcd != rcd) {
                atomic_fetch_add_explicit((device atomic_uint*)mismatches, 1u, memory_order_relaxed);
            }
            """)

    // A one-word mask remains available for long reductions and for A/B tests.
    // A four-word record can cache a common escaped exponent for up to 12 steps.
    private static let recordMode =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ESC_RECORDS"]?.lowercased() ?? "both"

    fileprivate static func buildPreTile2GPU(
        packed: MLXArray, w16: MLXArray, base: Int, k: Int, sk: Int, sizes: [Int]
    ) -> (tiled: MLXArray, escMask: MLXArray, mismatches: MLXArray, numTiles: Int) {
        let nsb = k / 32
        var tileRowsHost: [UInt32] = []
        var col = 0
        var numTiles = 0
        for nseg in sizes {
            let tiles = (nseg + 15) / 16
            for t in 0 ..< tiles {
                let first0 = t * 16
                let nb0 = min(first0, nseg - 8)
                let nb1 = first0 + 8 < nseg ? min(first0 + 8, nseg - 8) : nb0
                tileRowsHost.append(UInt32(col + nb0))
                tileRowsHost.append(UInt32(col + nb1))
                numTiles += 1
            }
            col += nseg
        }
        let tileRows = MLXArray(tileRowsHost, [numTiles, 2])
        let selected = recordMode == "both" || recordMode == "1"
            || recordMode == (sizes.count == 1 ? "o" : "q")
        let useRecords = selected && nsb <= 12 * sk
        let maskShape = useRecords ? [numTiles, sk, 4] : [numTiles, sk]
        let prm = MLXArray([
            UInt32(numTiles), UInt32(nsb), UInt32(sk), UInt32(useRecords ? 4 : 1),
            UInt32(base), 0, 0, 0,
        ], [8])
        let tileGrid = ((numTiles * nsb * 32 + 255) / 256) * 256
        let out = repackPreTile2Kernel(
            [packed, tileRows, w16, prm],
            grid: (tileGrid, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[numTiles, nsb, 192], maskShape],
            outputDTypes: [.uint32, .uint32],
            initValue: 0)
        let mm = verifyPreTile2Kernel(
            [out[0], out[1], packed, tileRows, w16, prm],
            grid: (tileGrid, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[1]], outputDTypes: [.uint32], initValue: 0)[0]
        let mode = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_COMPACT_PLANES"]?.lowercased() ?? "both"
        let enabled = mode == "both" || mode == "1" || mode == (sizes.count == 1 ? "o" : "q")
        if enabled && useRecords && sk == 8 && nsb >= 8 {
            let staged = compactTile(
                [out[0], out[1], prm], grid: (numTiles * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[numTiles, nsb, 192], [numTiles, sk, 1, 4]],
                outputDTypes: [.uint32, .uint32], initValue: 0)
            let checked = verifyCompactTile(
                [out[0], out[1], staged[0], staged[1], mm, prm],
                grid: (tileGrid, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[1]], outputDTypes: [.uint32], initValue: 0)[0]
            return (staged[0], staged[1], checked, numTiles)
        }
        return (out[0], out[1], mm, numTiles)
    }

    // Staging is a reversible change of byte order on the original verified 12-bit
    // tiles. Keep the entire 768-byte allocation per step. A separate final plane
    // holds the last 32 bytes only on overflow. Other steps never read that plane.
    private static let compactTile = MLXFast.metalKernel(
        name: "inkling2_bytes_compact_tile",
        inputNames: ["old", "flags", "prm"],
        outputNames: ["planes", "marks"],
        source: """
// One group per tile. The eight split streams keep the original K order
// at use time. Here the reverse walk only determines byte placement.
const uint nsb = prm[1], tile = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup, ks = simdgroup_index_in_threadgroup;
const uint ix = tile * 8u + ks;
const uint4 prior = ((const device uint4*)flags)[ix];
uint4 record = uint4(prior.x & 4095u, 0u, 0u, 0u);
device uint* tileBase = planes + size_t(tile) * nsb * 192u;
uint taken = 0u;
threadgroup uchar overflow[8 * 12 * 32];
threadgroup uint counts[8];
#pragma clang loop unroll(disable)
for (int ordinal = int((nsb - 1u - ks) >> 3u); ordinal >= 0; --ordinal) {
    const uint j = uint(ordinal), s = ks + 8u * j;
    const uint step = tile * nsb + s;
    if (prior.x & (0x10000u << j)) {
        const uint exact = bytes_cached_exp(prior, j) ^ prm[4];
        record[1u + (j >> 2u)] |= exact << ((j & 3u) * 8u);
    }
    const device uint* inputTile = old + size_t(step) * 192u;
    const uint4 a = ((const device uint4*)inputTile)[lane];
    const uint2 b = ((const device uint2*)(inputTile + 128u))[lane];
    uint4 x = uint4(a.xyz, bytes_pre_q67(a.x, a.y, a.z)) & uint4(0x87ff87ffu);
    uint4 y = uint4(a.w, b.x, b.y, bytes_pre_q67(a.w, b.x, b.y)) & uint4(0x87ff87ffu);
    // Rotate each original four-bit integer modulo 16. The implicit bit is one
    // for codes 7...14. Save the exact missing bit otherwise, including code 15.
    x += uint4(0x00800080u);
    y += uint4(0x00800080u);
    uint m = 0u;
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        m |= (((~x[p]) >> 10u) & 0x10001u) << p;
        m |= (((~y[p]) >> 10u) & 0x10001u) << (p + 4u);
    }
    x &= uint4(0x83ff83ffu);
    y &= uint4(0x83ff83ffu);
    m = (m & 255u) | ((m >> 8u) & 0xff00u);
    const bool spill = simd_any(popcount(m) > 2u);
    uint4 ax;
    ax.x = x.x | ((y.y & 0x03e003e0u) << 5);
    ax.y = x.y | ((y.y & 0x001f001fu) << 10);
    ax.z = x.z | ((y.z & 0x03e003e0u) << 5);
    ax.w = x.w | ((y.z & 0x001f001fu) << 10);
    const uint bx = y.x | ((y.w & 0x03e003e0u) << 5);
    const uint cx = (y.w & 0x001f001fu) | ((y.y & 0x80008000u) >> 10u)
        | ((y.z & 0x80008000u) >> 9u) | ((y.w & 0x80008000u) >> 8u);
    device uint* stream = tileBase + s * 184u;
    ((device uint4*)stream)[lane] = ax;
    (stream + 128u)[lane] = bx;
    ((device ushort*)(stream + 160u))[lane] = ushort((cx & 255u) | ((cx >> 8u) & 0xff00u));
    uint folded = m & 255u;
    if (spill) {
        overflow[(ks * 12u + taken) * 32u + lane] = uchar(m >> 8u);
        ++taken;
        record.x |= 1u << (j + 12u);
    } else {
        folded = m == 0u ? 15u : (ctz(m) | ((31u - clz(m)) << 4u));
    }
    ((device uchar*)(stream + 176u))[lane] = uchar(folded);
}
if (lane == 0u) counts[ks] = taken;
threadgroup_barrier(mem_flags::mem_threadgroup);
uint prefix = 0u;
for (uint t = 0u; t < ks; ++t) prefix += counts[t];
record.x |= prefix << 24u;
for (uint r = 0u; r < taken; ++r) {
    ((device uchar*)(tileBase + nsb * 184u + (prefix + r) * 8u))[lane]
        = overflow[(ks * 12u + r) * 32u + lane];
}
if (lane == 0u) ((device uint4*)marks)[ix] = record;
""",
        header: header)

    // The existing verifier already checks the original coalesced tiles against the
    // packed bank. Also check each reassembled code and its fast-path BF16 value.
    private static let verifyCompactTile = MLXFast.metalKernel(
        name: "inkling2_bytes_verify_compact_tile",
        inputNames: ["old", "flags", "planes", "marks", "priorMM", "prm"],
        outputNames: ["mismatches"],
        source: """
const uint nsb = prm[1], sk = prm[2], step = thread_position_in_grid.x >> 5u;
if (step >= prm[0] * nsb) return;
const uint lane = thread_position_in_grid.x & 31u, tile = step / nsb, s = step % nsb;
const uint ix = tile * sk + (s % sk), j = s / sk;
const uint4 prior = ((const device uint4*)flags)[ix];
const uint4 now = ((const device uint4*)marks)[ix];
const uint em = (now.x & 0x00ffffffu) >> j;
const device uint* inputTile = old + size_t(step) * 192u;
const uint4 a = ((const device uint4*)inputTile)[lane];
const uint2 b = ((const device uint2*)(inputTile + 128u))[lane];
const uint4 ref0 = uint4(a.xyz, bytes_pre_q67(a.x, a.y, a.z)) & uint4(0x87ff87ffu);
const uint4 ref1 = uint4(a.w, b.x, b.y, bytes_pre_q67(a.w, b.x, b.y)) & uint4(0x87ff87ffu);
const device uint* tileBase = planes + size_t(tile) * nsb * 192u;
const device uint* stream = tileBase + s * 184u;
bytes_cp_data blob;
blob.x = ((const device uint4*)stream)[lane];
blob.y.x = (stream + 128u)[lane];
blob.y.y = uint(((const device ushort*)(stream + 160u))[lane]);
uint folded = uint(((const device uchar*)(stream + 176u))[lane]);
bool badAddress = false;
if (em & 0x1000u) {
    const uint item = (now.x >> 24u) + popcount(em >> 12u) - 1u;
    if (item >= nsb) badAddress = true;
    else folded |= uint(((const device uchar*)(tileBase + nsb * 184u + item * 8u))[lane]) << 8u;
} else {
    folded = folded == 15u ? 0u : (1u << (folded & 15u)) | (1u << (folded >> 4u));
}
blob.mask = (folded & 255u) | ((folded & 0xff00u) << 8u);
uint4 first, second;
bytes_cp_parts(blob, first, second);
bool bad = badAddress || priorMM[0] != 0u || ((now.x ^ prior.x) & 4095u) != 0u;
if (lane == 0u && j == 0u) {
    const uint n = 1u + ((nsb - 1u - s) >> 3u);
    const uint allowed = (1u << n) - 1u;
    if (((now.x >> 12u) & 4095u & ~allowed) != 0u) bad = true;
    uint expectedHead = 0u;
    for (uint t = 0u; t < (s & 7u); ++t) {
        const uint word = marks[(tile * 8u + t) * 4u];
        expectedHead += popcount((word >> 12u) & 4095u);
    }
    if ((now.x >> 24u) != expectedHead) bad = true;
}
const uint code = bytes_cached_exp(now, j);
const bool expected = (prior.x & (0x10000u << j)) != 0u;
if ((code != 0u) != expected || (expected && (code ^ prm[4]) != bytes_cached_exp(prior, j))) bad = true;
const uint b2 = prm[4] * 0x00800080u;
#pragma unroll
for (uint p = 0u; p < 4u; ++p) {
    const uint recovered0 = bytes_cp_restore(first[p], blob.mask, p);
    const uint recovered1 = bytes_cp_restore(second[p], blob.mask, p + 4u);
    if (recovered0 != ref0[p] || recovered1 != ref1[p]) bad = true;
    if ((em & 1u) == 0u) {
        const uint above = b2 + 0x03800380u;
        if ((first[p] + above) - bytes_cp_select(blob.mask, p) != ref0[p] + b2
            || (second[p] + above) - bytes_cp_select(blob.mask, p + 4u) != ref1[p] + b2) bad = true;
    }
}
if (bad) atomic_fetch_add_explicit((device atomic_uint*)mismatches, 1u, memory_order_relaxed);
""",
        header: header)

    private static let preTilePackHelpers = """
inline void bytes_pack_pre8(uint2 s, uint cd, thread uint& u0, thread uint& u1, thread uint& u2) {
    uint q[8];
    const uint b[8] = {s.x&0xFFu,(s.x>>16)&0xFFu,(s.x>>8)&0xFFu,s.x>>24,s.y&0xFFu,(s.y>>16)&0xFFu,(s.y>>8)&0xFFu,s.y>>24};
    const uint c[8] = {cd&0xFu,(cd>>16)&0xFu,(cd>>4)&0xFu,(cd>>20)&0xFu,(cd>>8)&0xFu,(cd>>24)&0xFu,(cd>>12)&0xFu,cd>>28};
    #pragma unroll
    for (int t = 0; t < 8; t++) q[t] = ((b[t] & 0x80u) << 8) | (c[t] << 7) | (b[t] & 0x7Fu);
    const uint Q01 = q[0]|(q[1]<<16), Q23 = q[2]|(q[3]<<16), Q45 = q[4]|(q[5]<<16), Q67 = q[6]|(q[7]<<16);
    u0 = Q01 | ((Q67 & 0x07800780u) << 4);
    u1 = Q23 | ((Q67 & 0x00780078u) << 8);
#if INK2_QKV_Q67_ROT
    u2 = Q45 | rotate(Q67 & 0x80078007u, 28u);
#else
    u2 = Q45 | ((Q67 >> 1) & 0x40004000u) | ((Q67 & 0x00070007u) << 11);
#endif
}
#if INK2_QKV_Q67_ROT
inline bool bytes_verify_pre8_decode(uint2 s, uint cd, uint u0, uint u1, uint u2) {
    uint q[8];
    const uint b[8] = {s.x&0xFFu,(s.x>>16)&0xFFu,(s.x>>8)&0xFFu,s.x>>24,s.y&0xFFu,(s.y>>16)&0xFFu,(s.y>>8)&0xFFu,s.y>>24};
    const uint c[8] = {cd&0xFu,(cd>>16)&0xFu,(cd>>4)&0xFu,(cd>>20)&0xFu,(cd>>8)&0xFu,(cd>>24)&0xFu,(cd>>12)&0xFu,cd>>28};
    #pragma unroll
    for (int t = 0; t < 8; t++) q[t] = ((b[t] & 0x80u) << 8) | (c[t] << 7) | (b[t] & 0x7Fu);
    const uint Q01 = q[0]|(q[1]<<16), Q23 = q[2]|(q[3]<<16), Q45 = q[4]|(q[5]<<16), Q67 = q[6]|(q[7]<<16);
    return ((u0 & 0x87FF87FFu) == Q01) && ((u1 & 0x87FF87FFu) == Q23)
        && ((u2 & 0x87FF87FFu) == Q45) && (bytes_pre_q67(u0, u1, u2) == Q67);
}
#endif
inline bool bytes_pack_pre2_lane(
    const device uint* packed, const device uint* tileRows, uint nsb, uint tile, uint s, uint lane,
    thread uint4& a, thread uint2& b) {
    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), sub = (qid & 2u) | (lane & 1u);
    const device uint* s0 = packed + (size_t(tileRows[tile * 2u] + fm) * nsb + s) * 12u;
    const device uint* s1 = packed + (size_t(tileRows[tile * 2u + 1u] + fm) * nsb + s) * 12u;
    const uint c0 = s0[8u + sub], c1 = s1[8u + sub];
    uint u0, u1, u2, u3, u4, u5;
    bytes_pack_pre8(*((const device uint2*)(s0 + sub * 2u)), c0, u0, u1, u2);
    bytes_pack_pre8(*((const device uint2*)(s1 + sub * 2u)), c1, u3, u4, u5);
    a = uint4(u0, u1, u2, u3); b = uint2(u4, u5);
    return simd_any((bytes_escape_mask(c0) | bytes_escape_mask(c1)) != 0u);
}
"""

    private static let repackPreTile2Kernel = MLXFast.metalKernel(
        name: "inkling2_bytes_rows_repack_pretile2",
        inputNames: ["packed", "tileRows", "w16", "prm"],
        outputNames: ["tiled", "escMask"],
        source: """
const uint numTiles = prm[0], nsb = prm[1], sk = prm[2], step = thread_position_in_grid.x >> 5;
if (step >= numTiles * nsb) return;
const uint lane = thread_position_in_grid.x & 31u, tile = step / nsb, s = step % nsb;
uint4 a; uint2 b;
const bool anyE = bytes_pack_pre2_lane(packed, tileRows, nsb, tile, s, lane, a, b);
device uint* dst = tiled + size_t(step) * 192u;
((device uint4*)dst)[lane] = a; ((device uint2*)(dst + 128u))[lane] = b;
if (anyE) {
    const uint slot = tile * sk + (s % sk);
    const uint j = s / sk;
    if (prm[3] == 4u) {
        const uint g = lane >> 2;
        const uint rowIn8 = (g & 4u) | ((lane >> 1u) & 3u);
        const uint sub8 = (g & 2u) | (lane & 1u);
        uint bottom = 256u, top = 0u;
        for (uint part = 0u; part != 2u; ++part) {
            const uint row = tileRows[2u * tile + part] + rowIn8;
            const size_t blockNo = size_t(row) * nsb + s;
            uint pending = bytes_escape_mask(packed[blockNo * 12u + 8u + sub8]);
            while (pending) {
                const uint n = ctz(pending) >> 2u;
                pending &= pending - 1u;
                const uint t = ((n & 3u) << 1u) | (n >> 2u);
                const uint raw = w16[blockNo * 32u + sub8 * 8u + t];
                const uint e = (raw >> 7u) & 255u;
                bottom = min(bottom, e);
                top = max(top, e);
            }
        }
        const uint smallest = simd_min(bottom), largest = simd_max(top);
        if (lane == 0u) {
            device atomic_uint* record = (device atomic_uint*)(escMask + 4u * slot);
            const bool common = smallest == largest;
            const uint flags = (common ? 0x10001u : 1u) << j;
            atomic_fetch_or_explicit(record, flags, memory_order_relaxed);
            if (common && smallest != 0u) {
                const uint byteValue = smallest << (8u * (j & 3u));
                atomic_fetch_or_explicit(record + 1u + (j >> 2u), byteValue, memory_order_relaxed);
            }
        }
    } else if (lane == 0u) {
        atomic_fetch_or_explicit((device atomic_uint*)(escMask + slot), 1u << j, memory_order_relaxed);
    }
}
""",
        header: header + preTilePackHelpers)

    private static let verifyPreTile2Kernel = MLXFast.metalKernel(
        name: "inkling2_bytes_rows_verify_pretile2",
        inputNames: ["tiled", "escMask", "packed", "tileRows", "w16", "prm"],
        outputNames: ["mismatches"],
        source: """
const uint numTiles = prm[0], nsb = prm[1], sk = prm[2], step = thread_position_in_grid.x >> 5;
if (step >= numTiles * nsb) return;
const uint lane = thread_position_in_grid.x & 31u, tile = step / nsb, s = step % nsb;
uint4 ea; uint2 eb;
const bool anyE = bytes_pack_pre2_lane(packed, tileRows, nsb, tile, s, lane, ea, eb);
const device uint* tp = tiled + size_t(step) * 192u;
const uint4 a = ((const device uint4*)tp)[lane]; const uint2 b = ((const device uint2*)(tp + 128u))[lane];
bool bad = (any(a != ea) || any(b != eb));
#if INK2_QKV_Q67_ROT
{
    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), sub = (qid & 2u) | (lane & 1u);
    const device uint* s0 = packed + (size_t(tileRows[tile * 2u] + fm) * nsb + s) * 12u;
    const device uint* s1 = packed + (size_t(tileRows[tile * 2u + 1u] + fm) * nsb + s) * 12u;
    if (!bytes_verify_pre8_decode(*((const device uint2*)(s0 + sub * 2u)), s0[8u + sub], a.x, a.y, a.z)
        || !bytes_verify_pre8_decode(*((const device uint2*)(s1 + sub * 2u)), s1[8u + sub], a.w, b.x, b.y)) {
        bad = true;
    }
}
#endif
const uint slot = tile * sk + (s % sk), j = s / sk;
if (prm[3] == 4u) {
    const uint4 record = ((const device uint4*)escMask)[slot];
    const uint bit = 1u << j;
    const bool present = (record.x & bit) != 0u;
    const bool common = (record.x & (bit << 16u)) != 0u;
    const uint saved = bytes_cached_exp(record, j);
    if (lane == 0u) {
        if (present != anyE || (!present && common) || (!common && saved != 0u)) bad = true;
        if (j == 0u) {
            const uint count = 1u + (nsb - 1u - s) / sk;
            const uint used = (1u << count) - 1u;
            if (record.x & ~(used * 0x10001u)) bad = true;
            for (uint u = count; u < 12u; ++u) {
                if (bytes_cached_exp(record, u) != 0u) bad = true;
            }
        }
    }
    if (anyE) {
        const uint rowIn8 = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
        const uint sub8 = ((lane >> 2u) & 2u) | (lane & 1u);
        const uint baseVal = prm[4];
        uint low = 256u, high = 0u;
        for (uint part = 0u; part < 2u; ++part) {
            const uint row = tileRows[2u * tile + part] + rowIn8;
            const size_t offset8 = (size_t(row) * nsb + s) * 32u + sub8 * 8u;
            const uint3 v = part == 0u ? a.xyz : uint3(a.w, b.x, b.y);
            const uint4 pairs = uint4(v, bytes_pre_q67(v.x, v.y, v.z));
            for (uint t = 0u; t < 8u; ++t) {
                const uint raw = w16[offset8 + t];
                const uint e = (raw >> 7u) & 255u;
                const bool outside = e < baseVal || e >= baseVal + 15u;
                const uint q = pairs[t >> 1u] >> (16u * (t & 1u));
                const uint code = (q >> 7u) & 15u;
                if ((code == 15u) != outside) bad = true;
                if (outside) {
                    low = min(low, e);
                    high = max(high, e);
                }
                const uint decoded = outside ? (common ? saved : e) : baseVal + code;
                if (((q & 0x807fu) | (decoded << 7u)) != raw) bad = true;
            }
        }
        const uint smallest = simd_min(low), largest = simd_max(high);
        if (smallest > 255u || common != (smallest == largest)) bad = true;
    }
} else if (lane == 0u && anyE != (((escMask[slot] >> j) & 1u) != 0u)) {
    bad = true;
}
if (bad) atomic_fetch_add_explicit((device atomic_uint*)mismatches, 1u, memory_order_relaxed);
""",
        header: header + preTilePackHelpers)

    /// 0-ULP bit-exact 1-row lossless `k4` GEMV for prefill unembedding (`lm_head`):
    /// matches MLX `gemv_bfloat16_bm8_bn1_sm1_sn32_tm4_tn4` FP32 K-order (`BM=8, TM=2, PF=2`, 36 GPR, 0 B spill).
    fileprivate static let prefillGemvKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_prefill_gemv",
        inputNames: ["x", "packed", "esc", "offs"],
        outputNames: ["out"],
        source: """
constexpr int NSB = K / 32, ROW_STRIDE = NSB * 12, N_ITER = K / 128;
const uint lane = thread_index_in_simdgroup, simd_gid = simdgroup_index_in_threadgroup;
int out_row = int(threadgroup_position_in_grid.x) * 16 + int(simd_gid) * 2;
if (out_row >= N) return;
out_row = (out_row + 2 <= N) ? out_row : (N - 2);
const uint sbInIter = lane >> 3, sub = (lane >> 1) & 3u, hi = lane & 1u;
const uint smOff = sbInIter * 12u + sub * 2u + hi, cdOff = sbInIter * 12u + 8u + sub;
const device uint* r0 = packed + size_t(out_row) * ROW_STRIDE;
const device uint* r1 = r0 + ROW_STRIDE;
uint sm0 = r0[smOff], cd0 = r0[cdOff], sm1 = r1[smOff], cd1 = r1[cdOff];
float a0 = 0.0f, a1 = 0.0f;
const uint b2 = (uint(BASE) * 0x10001u) << 7;
#pragma clang loop unroll(disable)
for (int i = 0; i < N_ITER; i++) {
    const uint col0 = uint(i) * 128u + lane * 4u;
    const uint2 x2 = *((const device uint2*)(x + col0));
    const float2 xv0 = float2(as_type<bfloat2>(x2.x));
    const float2 xv1 = float2(as_type<bfloat2>(x2.y));
    uint nsm0 = 0u, ncd0 = 0u, nsm1 = 0u, ncd1 = 0u;
    if (i + 1 < N_ITER) {
        const uint offN = uint(i + 1) * 48u;
        nsm0 = r0[offN + smOff]; ncd0 = r0[offN + cdOff];
        nsm1 = r1[offN + smOff]; ncd1 = r1[offN + cdOff];
    }
    #pragma unroll
    for (int tm = 0; tm < 2; tm++) {
        const uint sm = tm == 0 ? sm0 : sm1, cd = tm == 0 ? cd0 : cd1;
        const uint ch = hi ? (cd >> 8) : cd;
        uint p01 = ((sm << 8) & 0x80008000u) | (sm & 0x007F007Fu) | (((ch & 0x000F000Fu) << 7) + b2);
        uint p23 = (sm & 0x80008000u) | ((sm >> 8) & 0x007F007Fu) | (((ch & 0x00F000F0u) << 3) + b2);
        const uint cm = ch & 0x00FF00FFu;
        const uint m = (((cm & 0x00770077u) + 0x00110011u) & cm) & 0x00880088u;
        if (__builtin_expect(m != 0u, 0)) {
            const uint rw = uint(out_row + tm);
            if (m & 0x00000008u) { uint e = bytes_escape(esc, offs, rw, col0 + 0u); p01 = (p01 & 0xFFFF807Fu) | (e << 7); }
            if (m & 0x00080000u) { uint e = bytes_escape(esc, offs, rw, col0 + 1u); p01 = (p01 & 0x807FFFFFu) | (e << 23); }
            if (m & 0x00000080u) { uint e = bytes_escape(esc, offs, rw, col0 + 2u); p23 = (p23 & 0xFFFF807Fu) | (e << 7); }
            if (m & 0x00800000u) { uint e = bytes_escape(esc, offs, rw, col0 + 3u); p23 = (p23 & 0x807FFFFFu) | (e << 23); }
        }
        const bfloat2 w01 = as_type<bfloat2>(p01), w23 = as_type<bfloat2>(p23);
        float a = tm == 0 ? a0 : a1;
        a = fma(float(w01.x), xv0.x, a); a = fma(float(w01.y), xv0.y, a);
        a = fma(float(w23.x), xv1.x, a); a = fma(float(w23.y), xv1.y, a);
        if (tm == 0) a0 = a; else a1 = a;
    }
    sm0 = nsm0; cd0 = ncd0; sm1 = nsm1; cd1 = ncd1;
}
#pragma unroll
for (ushort sn = 16; sn >= 1; sn >>= 1) {
    a0 += simd_shuffle_down(a0, sn);
    a1 += simd_shuffle_down(a1, sn);
}
if (lane == 0u) {
    out[out_row] = static_cast<bfloat>(a0);
    out[out_row + 1] = static_cast<bfloat>(a1);
}
""",
        header: header)

    /// `rowProduct`'s tiled kernel with the interleaved coded weight load and BF16 MMA operands:
    /// same geometry, MMA sequence, split-K order and rounding, so `[rows, N]` equals
    /// `rowProduct(x, W)` bit for bit for 1 ... 8 rows.
    private static let productKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_rows_product",
        inputNames: ["x", "packed", "esc", "offs"],
        outputNames: ["out"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const int sg = int(simdgroup_index_in_threadgroup);
            const int ks = sg % SK;
            const int ns = sg / SK;
            const int count = x_shape[0];
            const int tile = int(threadgroup_position_in_grid.x);
            threadgroup float buf[SK * NSG * 64];
            threadgroup float* mine = buf + (ks * NSG + ns) * 64;
            const int nb = min(tile * 8 * NSG + ns * 8, N - 8);
            const int qid = int(lane) / 4;
            const int fm = (qid & 4) + ((int(lane) / 2) % 4);
            const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
            const uint sh = (fm & 1) ? 16u : 0u;
            const uint wrow = uint(nb + fm);
            const uint xo0 = uint(min(fn, count - 1) * K);
            const uint xo1 = uint(min(fn + 1, count - 1) * K);
            const bool sameX = (xo1 == xo0);
            const int sub = fn / 2;
            const int woff = sub * 8;
            const int xoff = (fm / 2) * 8;
            const device uint* sbPtr = packed + (size_t(wrow) * (K / 32) + ks) * 12;
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            if (ks < K / 32) {
                uint2 sCur = *((const device uint2*)(sbPtr + sub * 2));
                uint cCur = sbPtr[8 + sub];
                for (int s = ks; s < K / 32; s += SK) {
                    uint2 sNxt;
                    uint cNxt;
                    const int sn = s + SK;
                    const device uint* nextPtr = sbPtr + SK * 12;
                    if (sn < K / 32) {
                        sNxt = *((const device uint2*)(nextPtr + sub * 2));
                        cNxt = nextPtr[8 + sub];
                    }
                    const int kx = s * 32 + xoff;
                    const uint4 ux = *((const device uint4*)(x + xo0 + kx));
                    const bfloat4 ub = as_type<bfloat4>(ushort4(ux >> sh));
                    const bfloat4 vb = sameX
                        ? ub
                        : as_type<bfloat4>(ushort4((*((const device uint4*)(x + xo1 + kx))) >> sh));
                    const uint4 wp = bytes_k4_decode8_u4(
                        sCur, cCur, esc, offs, wrow, s * 32 + woff, uint(BASE));
                    bytes_mma_4x_bf16(acc, wp, ub, vb);
                    if (sn < K / 32) {
                        sCur = sNxt;
                        cCur = cNxt;
                    }
                    sbPtr = nextPtr;
                }
            }
            simdgroup_store(acc, mine, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int total = NSG * 64;
            for (int e = int(thread_index_in_threadgroup); e < total;
                 e += int(threads_per_threadgroup.x)) {
                const int nl = e % 8;
                const int c = (e / 8) % 8;
                const int sn = e / 64;
                if (c >= count) {
                    continue;
                }
                const int first = tile * 8 * NSG + sn * 8;
                const int n = min(first, N - 8) + nl;
                if (n < first) {
                    continue;
                }
                const int at = nl * 8 + c;
                float value = buf[(0 * NSG + sn) * 64 + at];
                for (int s = 1; s < SK; s++) {
                    value += buf[(s * NSG + sn) * 64 + at];
                }
                out[size_t(c) * N + n] = static_cast<T>(value);
            }
            """,
        header: header)

    /// Segmented multi-row MMA product (1 ... 8 rows) reading a single interleaved coded bank:
    /// bit-identical to `Inkling2Kernels.segmentedKernel` with BF16 operands, reading 75 % of bytes.
    fileprivate static let segmentedKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_segmented_product",
        inputNames: ["x0", "x1", "x2", "packed", "esc", "offs", "liveRows"],
        outputNames: ["out"],
        source: """
constexpr int NSB = K / 32;
const uint lane = thread_index_in_simdgroup;
const int ks = int(simdgroup_index_in_threadgroup), count = x0_shape[0];
const int lr = min(count, max(1, liveRows[0]));
const int sizes[8] = {N0, N1, N2, N3, N4, N5, N6, N7};
const int sources[8] = {X0, X1, X2, X3, X4, X5, X6, X7};
int tile = int(threadgroup_position_in_grid.x), seg = 0, col = 0;
for (; seg < NSEG - 1; seg++) {
    const int tiles = (sizes[seg] + 8 * NR - 1) / (8 * NR);
    if (tile < tiles) break;
    tile -= tiles; col += sizes[seg];
}
const int nseg = sizes[seg], first0 = tile * 8 * NR, nb0 = nseg >= 8 ? min(first0, nseg - 8) : 0, valid = min(8, nseg);
const int qid = int(lane) / 4, fm = (qid & 4) + ((int(lane) / 2) % 4), fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
const uint sh = (fm & 1) ? 16u : 0u;
const int sub = fn / 2, xoff = (fm / 2) * 8;
const uint wrow0 = uint(col + nb0 + min(fm, valid - 1));
threadgroup float buf[SK * 64 * NR];
if constexpr (NR == 2) {
    const int first1 = first0 + 8;
    const int nb1 = first1 < nseg ? (nseg >= 8 ? min(first1, nseg - 8) : 0) : nb0;
    const int srcId = sources[seg];
    const device T* xsel = srcId == 0 ? x0 : srcId == 1 ? x1 : x2;
    const uint rowDelta = uint(nb1 - nb0);
    const uint sbDelta = TILE
        ? ((uint(col + nb1) >> 3) - (uint(col + nb0) >> 3)) * uint(NSB * 96)
        : rowDelta * uint(NSB * 12);
    const uint sbBase = TILE
        ? (uint(col + nb0) >> 3) * uint(NSB * 96)
        : (wrow0 * uint(NSB * 12) + uint(sub * 2));
    const uint cOff = 8u - uint(sub);
    const uint xBase = uint(min(sub, lr - 1)) * uint(K) + uint(xoff);
    const device T* xBasePtr = xsel + xBase;
    const uint baseLane = lane & ~9u;
    const uint src01 = uint(bytes_shuf_lane(baseLane, min(fn, lr - 1)))
        | (uint(bytes_shuf_lane(baseLane, min(fn + 1, lr - 1))) << 16);
    const uint xo0 = uint(min(fn, lr - 1) * K), xo1 = uint(min(fn + 1, lr - 1) * K);
    const device T* xp0 = xsel + xo0 + uint(xoff);
    const uint xDelta = xo1 - xo0;
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    if constexpr (TILE) {
        if (ks < NSB) {
            const device uint* tp0 = packed + sbBase + uint(ks) * 96u;
            uint2 s0 = ((const device uint2*)tp0)[lane];
            uint c0 = tp0[64u + lane];
            uint2 s1 = ((const device uint2*)(tp0 + sbDelta))[lane];
            uint c1 = (tp0 + sbDelta)[64u + lane];
            int s = ks;
            #pragma clang loop unroll(disable)
            for (; s + SK < NSB; s += SK) {
                tp0 += uint(SK * 96);
                const uint2 ns0 = ((const device uint2*)tp0)[lane];
                const uint nc0 = tp0[64u + lane];
                const uint2 ns1 = ((const device uint2*)(tp0 + sbDelta))[lane];
                const uint nc1 = (tp0 + sbDelta)[64u + lane];
                bfloat4 ub, vb;
                if constexpr (SHUF) {
                    const uint4 xw = *((const device uint4*)(xBasePtr + uint(s) * 32u));
                    const uint2 mr = as_type<uint2>(ushort4(xw >> sh));
                    const ushort s0L = ushort(src01), s1L = ushort(src01 >> 16);
                    ub = as_type<bfloat4>(uint2(simd_shuffle(mr.x, s0L), simd_shuffle(mr.y, s0L)));
                    vb = as_type<bfloat4>(uint2(simd_shuffle(mr.x, s1L), simd_shuffle(mr.y, s1L)));
                } else {
                    const uint kOff = uint(s) * 32u;
                    ub = as_type<bfloat4>(ushort4((*((const device uint4*)(xp0 + kOff))) >> sh));
                    vb = xDelta == 0u ? ub : as_type<bfloat4>(ushort4((*((const device uint4*)(xp0 + xDelta + kOff))) >> sh));
                }
                bytes_decode_mma_2x4_bf16(acc0, acc1, s0, c0, s1, c1, esc, offs, wrow0, wrow0 + rowDelta, s * 32 + sub * 8, uint(BASE), ub, vb);
                s0 = ns0; c0 = nc0; s1 = ns1; c1 = nc1;
            }
            {
                bfloat4 ub, vb;
                if constexpr (SHUF) {
                    const uint4 xw = *((const device uint4*)(xBasePtr + uint(s) * 32u));
                    const uint2 mr = as_type<uint2>(ushort4(xw >> sh));
                    const ushort s0L = ushort(src01), s1L = ushort(src01 >> 16);
                    ub = as_type<bfloat4>(uint2(simd_shuffle(mr.x, s0L), simd_shuffle(mr.y, s0L)));
                    vb = as_type<bfloat4>(uint2(simd_shuffle(mr.x, s1L), simd_shuffle(mr.y, s1L)));
                } else {
                    const uint kOff = uint(s) * 32u;
                    ub = as_type<bfloat4>(ushort4((*((const device uint4*)(xp0 + kOff))) >> sh));
                    vb = xDelta == 0u ? ub : as_type<bfloat4>(ushort4((*((const device uint4*)(xp0 + xDelta + kOff))) >> sh));
                }
                bytes_decode_mma_2x4_bf16(acc0, acc1, s0, c0, s1, c1, esc, offs, wrow0, wrow0 + rowDelta, s * 32 + sub * 8, uint(BASE), ub, vb);
            }
        }
    } else {
        #pragma clang loop unroll(disable)
        for (int s = ks; s < NSB; s += SK) {
            const uint sb0 = sbBase + uint(s) * 12u;
            const uint2 s0 = *((const device uint2*)(packed + sb0));
            const uint c0 = packed[sb0 + cOff];
            const uint2 s1 = *((const device uint2*)(packed + sb0 + sbDelta));
            const uint c1 = packed[sb0 + sbDelta + cOff];
            bfloat4 ub, vb;
            if constexpr (SHUF) {
                const uint4 xw = *((const device uint4*)(xBasePtr + uint(s) * 32u));
                const uint2 mr = as_type<uint2>(ushort4(xw >> sh));
                const ushort s0L = ushort(src01), s1L = ushort(src01 >> 16);
                ub = as_type<bfloat4>(uint2(simd_shuffle(mr.x, s0L), simd_shuffle(mr.y, s0L)));
                vb = as_type<bfloat4>(uint2(simd_shuffle(mr.x, s1L), simd_shuffle(mr.y, s1L)));
            } else {
                const uint kOff = uint(s) * 32u;
                ub = as_type<bfloat4>(ushort4((*((const device uint4*)(xp0 + kOff))) >> sh));
                vb = xDelta == 0u ? ub : as_type<bfloat4>(ushort4((*((const device uint4*)(xp0 + xDelta + kOff))) >> sh));
            }
            bytes_decode_mma_2x4_bf16(acc0, acc1, s0, c0, s1, c1, esc, offs, wrow0, wrow0 + rowDelta, s * 32 + sub * 8, uint(BASE), ub, vb);
        }
    }
    threadgroup float* mine0 = buf + ks * 128;
    simdgroup_store(acc0, mine0, 8); simdgroup_store(acc1, mine0 + 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int countE = min(int(x0_shape[0]), max(1, liveRows[0]));
    int tileE = int(threadgroup_position_in_grid.x), segE = 0, colE = 0;
    for (; segE < NSEG - 1; segE++) {
        const int tiles = (sizes[segE] + 15) / 16;
        if (tileE < tiles) break;
        tileE -= tiles; colE += sizes[segE];
    }
    const int nsegE = sizes[segE], first0E = tileE * 16, first1E = first0E + 8;
    const bool has1E = first1E < nsegE;
    const int nb0E = nsegE >= 8 ? min(first0E, nsegE - 8) : 0;
    const int nb1E = has1E ? (nsegE >= 8 ? min(first1E, nsegE - 8) : 0) : nb0E, validE = min(8, nsegE);
    for (int e = int(thread_index_in_threadgroup); e < 128; e += int(threads_per_threadgroup.x)) {
        const int h = e >> 6, le = e & 63, nl = le % 8, c = le / 8;
        if (c >= countE || nl >= validE || (h == 1 && !has1E)) continue;
        const int first = h == 0 ? first0E : first1E, nb = h == 0 ? nb0E : nb1E, n = nb + nl;
        if (n < first || n >= nsegE) continue;
        const int at = h * 64 + nl * 8 + c;
        float v = buf[at]; for (int s = 1; s < SK; s++) v += buf[s * 128 + at];
        out[size_t(c) * NTOT + colE + n] = static_cast<OT>(v);
    }
} else {
    const int srcId = sources[seg];
    const device T* xsel = srcId == 0 ? x0 : srcId == 1 ? x1 : x2;
    const uint sbBase = wrow0 * uint(NSB * 12) + uint(sub * 2);
    const uint cOff = 8u - uint(sub);
    const uint xBase = uint(min(sub, lr - 1)) * uint(K) + uint(xoff);
    const device T* xBasePtr = xsel + xBase;
    const uint baseLane = lane & ~9u;
    const uint src01 = uint(bytes_shuf_lane(baseLane, min(fn, lr - 1)))
        | (uint(bytes_shuf_lane(baseLane, min(fn + 1, lr - 1))) << 16);
    const uint xo0 = uint(min(fn, lr - 1) * K), xo1 = uint(min(fn + 1, lr - 1) * K);
    const device T* xp0 = xsel + xo0 + uint(xoff);
    const uint xDelta = xo1 - xo0;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma clang loop unroll(disable)
    for (int s = ks; s < NSB; s += SK) {
        const uint sb0 = sbBase + uint(s) * 12u;
        const uint2 s0 = *((const device uint2*)(packed + sb0));
        const uint c0 = packed[sb0 + cOff];
        bfloat4 ub, vb;
        if constexpr (SHUF) {
            const uint4 xw = *((const device uint4*)(xBasePtr + uint(s) * 32u));
            const uint2 mr = as_type<uint2>(ushort4(xw >> sh));
            const ushort s0L = ushort(src01), s1L = ushort(src01 >> 16);
            ub = as_type<bfloat4>(uint2(simd_shuffle(mr.x, s0L), simd_shuffle(mr.y, s0L)));
            vb = as_type<bfloat4>(uint2(simd_shuffle(mr.x, s1L), simd_shuffle(mr.y, s1L)));
        } else {
            const uint kOff = uint(s) * 32u;
            ub = as_type<bfloat4>(ushort4((*((const device uint4*)(xp0 + kOff))) >> sh));
            vb = xDelta == 0u ? ub : as_type<bfloat4>(ushort4((*((const device uint4*)(xp0 + xDelta + kOff))) >> sh));
        }
        bytes_decode_mma_4x_bf16(acc, s0, c0, esc, offs, wrow0, s * 32 + sub * 8, uint(BASE), ub, vb);
    }
    simdgroup_store(acc, buf + ks * 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(thread_index_in_threadgroup); e < 64; e += int(threads_per_threadgroup.x)) {
        const int nl = e % 8, c = e / 8, n = nb0 + nl;
        if (c >= lr || nl >= valid || n < first0 || n >= nseg) continue;
        const int at = nl * 8 + c;
        float v = buf[at]; for (int s = 1; s < SK; s++) v += buf[s * 64 + at];
        out[size_t(c) * NTOT + col + n] = static_cast<OT>(v);
    }
}
""",
        header: header)

    fileprivate static let segmentedPreSource = """
constexpr int NSB = K / 32;
constexpr uint B2 = (uint(BASE) * 0x10001u) << 7;
const uint lane = thread_index_in_simdgroup;
const int ks = int(simdgroup_index_in_threadgroup), count = PAIRED_X ? PAIR_ROWS : x0_shape[0];
const int lr = min(count, max(1, FLAT_PAIRS ? ink2_load_live_rows(liveRows) : liveRows[0]));
const int sizes[8] = {N0, N1, N2, N3, N4, N5, N6, N7};
const int sources[8] = {X0, X1, X2, X3, X4, X5, X6, X7};
const int gtile = int(threadgroup_position_in_grid.x);
int tile = gtile, seg = 0, col = 0;
for (; seg < NSEG - 1; seg++) {
    const int tiles = (sizes[seg] + 15) / 16;
    if (tile < tiles) break;
    tile -= tiles; col += sizes[seg];
}
const int nseg = sizes[seg], first0 = tile * 16, nb0 = min(first0, nseg - 8);
const uint d1 = uint(((first0 + 8 < nseg) ? min(first0 + 8, nseg - 8) : nb0) - nb0);
const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = ((qid & 2u) << 1) + ((lane & 1u) << 1);
const uint sh = (fm & 1u) ? 16u : 0u;
const uint sub = fn >> 1, xoff = (fm >> 1) * 8u;
const uint wrow0 = uint(col + nb0) + fm;
const int srcId = sources[seg];
const device T* xsel = FLAT_PAIRS ? x0 + size_t(srcId) * 4u * uint(K)
    : (srcId == 0 ? x0 : srcId == 1 ? x1 : x2);
const device T* xP = xsel + min(sub, uint(lr - 1)) * uint(K) + xoff + uint(ks) * 32u;
const uint baseLane = lane & ~9u;
const uint src01 = uint(bytes_shuf_lane(baseLane, min(int(fn), lr - 1)))
    | (uint(bytes_shuf_lane(baseLane, min(int(fn + 1u), lr - 1))) << 16);
const uint xo0 = uint(min(int(fn), lr - 1) * K), xo1 = uint(min(int(fn + 1u), lr - 1) * K);
const device T* xp0 = xsel + xo0 + xoff + uint(ks) * 32u;
const uint xDelta = xo1 - xo0;
const device uint4* pairInput = (const device uint4*)(xsel + (PAIRED_X && fn != 0u ? 2u * K : 0u))
    + uint(ks) * 8u + fm;
uint4 record = uint4(0u);
uint em;
if constexpr (CACHE_EXP) {
    record = ((const device uint4*)escMask)[gtile * SK + ks];
    em = COMPACT ? (record.x & 0x00ffffffu) : record.x;
} else {
    em = escMask[gtile * SK + ks];
}
threadgroup float buf[SK * 128];
simdgroup_float8x8 a0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_float8x8 a1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
if constexpr (COMPACT) {
    if (ks < NSB) {
        const device uint* tp = packed + size_t(gtile) * NSB * 192u;
        #pragma clang loop unroll(disable)
        for (int s = ks; s < NSB; s += SK) {
            bytes_cp_data cur = bytes_cp_load<COMPACT, NSB>(tp, uint(s), lane, em, record.x >> 24u);
            bfloat4 ub, vb;
            if constexpr (PAIRED_X) {
                const uint4 xy = *pairInput; pairInput += SK * 8u;
                ub = as_type<bfloat4>(ushort4(xy));
                vb = as_type<bfloat4>(ushort4(xy >> 16u));
            } else if constexpr (SHUF) {
                const uint4 xw = *((const device uint4*)xP); xP += SK * 32u;
                const uint2 mr = as_type<uint2>(ushort4(xw >> sh));
                ub = as_type<bfloat4>(uint2(simd_shuffle(mr.x, ushort(src01)), simd_shuffle(mr.y, ushort(src01))));
                vb = as_type<bfloat4>(uint2(simd_shuffle(mr.x, ushort(src01 >> 16)), simd_shuffle(mr.y, ushort(src01 >> 16))));
            } else {
                ub = as_type<bfloat4>(ushort4((*((const device uint4*)xp0)) >> sh));
                vb = xDelta == 0u ? ub : as_type<bfloat4>(ushort4((*((const device uint4*)(xp0 + xDelta))) >> sh));
                xp0 += SK * 32u;
            }
            bytes_cp_mma(a0, a1, cur, (em & 1u) != 0u, esc, offs, wrow0, d1, uint(s) * 32u + sub * 8u, B2, ub, vb, record, uint(s) / uint(SK));
            em >>= 1;
        }
    }
} else {
    if (ks < NSB) {
        const device uint* tp = packed + (size_t(gtile) * NSB + ks) * 192u;
        uint4 wA = ((const device uint4*)tp)[lane];
        uint2 wB = ((const device uint2*)(tp + 128u))[lane];
        #pragma clang loop unroll(disable)
        for (int s = ks; s < NSB; s += SK) {
            uint4 nA = uint4(0u); uint2 nB = uint2(0u);
            if (s + SK < NSB) {
                tp += SK * 192u;
                nA = ((const device uint4*)tp)[lane];
                nB = ((const device uint2*)(tp + 128u))[lane];
            }
            bfloat4 ub, vb;
            if constexpr (PAIRED_X) {
                const uint4 xy = *pairInput; pairInput += SK * 8u;
                ub = as_type<bfloat4>(ushort4(xy));
                vb = as_type<bfloat4>(ushort4(xy >> 16u));
            } else if constexpr (SHUF) {
                const uint4 xw = *((const device uint4*)xP); xP += SK * 32u;
                const uint2 mr = as_type<uint2>(ushort4(xw >> sh));
                ub = as_type<bfloat4>(uint2(simd_shuffle(mr.x, ushort(src01)), simd_shuffle(mr.y, ushort(src01))));
                vb = as_type<bfloat4>(uint2(simd_shuffle(mr.x, ushort(src01 >> 16)), simd_shuffle(mr.y, ushort(src01 >> 16))));
            } else {
                ub = as_type<bfloat4>(ushort4((*((const device uint4*)xp0)) >> sh));
                vb = xDelta == 0u ? ub : as_type<bfloat4>(ushort4((*((const device uint4*)(xp0 + xDelta))) >> sh));
                xp0 += SK * 32u;
            }
            bytes_pre_mma_2x<CACHE_EXP, SK>(a0, a1, wA, wB, em, esc, offs, wrow0, d1, uint(s) * 32u + sub * 8u, B2, ub, vb, record, uint(s));
            wA = nA; wB = nB; em >>= 1;
        }
    }
}
threadgroup float* mine = buf + ks * 128;
simdgroup_store(a0, mine, 8); simdgroup_store(a1, mine + 64, 8);
threadgroup_barrier(mem_flags::mem_threadgroup);
const int countE = min(PAIRED_X ? PAIR_ROWS : int(x0_shape[0]), max(1, liveRows[0]));
int tileE = int(threadgroup_position_in_grid.x), segE = 0, colE = 0;
for (; segE < NSEG - 1; segE++) {
    const int tiles = (sizes[segE] + 15) / 16;
    if (tileE < tiles) break;
    tileE -= tiles; colE += sizes[segE];
}
const int nsegE = sizes[segE], first0E = tileE * 16;
for (int e = int(thread_index_in_threadgroup); e < 128; e += int(threads_per_threadgroup.x)) {
    const int h = e >> 6, le = e & 63, nl = le & 7, c = le >> 3;
    const int first = first0E + h * 8;
    if (c >= countE || first >= nsegE) continue;
    const int nb = min(first, nsegE - 8), n = nb + nl;
    if (n < first || n >= nsegE) continue;
    const int at = h * 64 + nl * 8 + c;
    float v = buf[at]; for (int s = 1; s < SK; s++) v += buf[s * 128 + at];
    out[size_t(c) * NTOT + colE + n] = static_cast<OT>(v);
}
"""

    /// Tile-interleaved NR=2 PF=1 Pre-Add `segmentedKernel` (single linear stream with `uint4+uint2`,
    /// uniform `escMask` eliminating per-step `simd_any`, 57 GPR / 0 B spill on `applegpu_g17s`, 0-ULP).
    fileprivate static let segmentedPreKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_segmented_pre_product",
        inputNames: ["x0", "x1", "x2", "packed", "esc", "offs", "escMask", "liveRows"],
        outputNames: ["out"],
        source: segmentedPreSource,
        header: header + "\n" + Inkling2Kernels.liveRowsLoadHeader)

    /// Identical to `segmentedPreKernel` with an unused `slcDep` binding to anchor a concurrent
    /// `slcTouchKernel` launch in MLX's scheduler (0 extra instructions, 0-ULP).
    fileprivate static let segmentedPreTouchKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_segmented_pre_product_touch",
        inputNames: ["x0", "x1", "x2", "packed", "esc", "offs", "escMask", "liveRows", "slcDep"],
        outputNames: ["out"],
        source: "(void)slcDep;\n" + segmentedPreSource,
        header: header + "\n" + Inkling2Kernels.liveRowsLoadHeader)


    // Reuse the certified packed tiles and escape metadata. Only the launched tile
    // range and the destination row stride differ between these two products.
    private static func gatePartition(gate: Bool, dependency: Bool) -> MLXFast.MLXFastKernel {
        let mapTile = """
constexpr int gateTile = (N0 + 15) / 16 + (N1 + 15) / 16 + (N2 + 15) / 16;
constexpr int gateTiles = (N3 + 15) / 16;
constexpr bool gateOnly = \(gate ? "true" : "false");
const int launchTile = int(threadgroup_position_in_grid.x);
const int gtile = gateOnly ? launchTile + gateTile
    : launchTile + (launchTile < gateTile ? 0 : gateTiles);
"""
        let store = """
const int outCol = gateOnly ? n : colE + n - (segE > 3 ? N3 : 0);
    out[size_t(c) * (gateOnly ? N3 : NTOT - N3) + outCol] = static_cast<OT>(v);
"""
        let src = segmentedPreSource
            .replacingOccurrences(of: "const int gtile = int(threadgroup_position_in_grid.x);", with: mapTile)
            .replacingOccurrences(of: "int tileE = int(threadgroup_position_in_grid.x),", with: "int tileE = gtile,")
            .replacingOccurrences(of: "out[size_t(c) * NTOT + colE + n] = static_cast<OT>(v);", with: store)
        return MLXFast.metalKernel(
            name: "inkling2_bytes_partition_" + (gate ? "gate" : "qkv") + (dependency ? "_dep" : ""),
            inputNames: ["x0", "x1", "x2", "packed", "esc", "offs", "escMask", "liveRows"]
                + (dependency ? ["producer"] : []),
            outputNames: ["out"],
            source: (dependency ? "(void)producer;\n" : "") + src,
            header: header + "\n" + Inkling2Kernels.liveRowsLoadHeader)
    }

    fileprivate static let qkvCore = gatePartition(gate: false, dependency: false)
    fileprivate static let qkvCoreDep = gatePartition(gate: false, dependency: true)
    fileprivate static let qkvGate = gatePartition(gate: true, dependency: true)

    /// Concurrent SLC weight pre-load touch kernel: streams `[0, NVEC4)` strided `uint4` elements in
    /// 4x-unrolled coalesced bursts (`TGS × 256` threads, 0 B TG mem, 0 barriers) on idle GPU cores
    /// alongside an immediately preceding low-occupancy kernel.
    fileprivate static let slcTouchKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_slc_touch",
        inputNames: ["buf", "orderDep"],
        outputNames: ["out"],
        source: """
(void)orderDep;
const device uint4* src = (const device uint4*)buf;
const uint gid = thread_position_in_grid.x;
const uint stride = threads_per_grid.x;
uint acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
uint i = gid;
const uint end = uint(NVEC4);
const uint s2 = stride * 2u, s3 = stride * 3u, s4 = stride * 4u;
for (; i + s3 < end; i += s4) {
    const uint4 v0 = src[i * uint(STRIDE)];
    const uint4 v1 = src[(i + stride) * uint(STRIDE)];
    const uint4 v2 = src[(i + s2) * uint(STRIDE)];
    const uint4 v3 = src[(i + s3) * uint(STRIDE)];
    acc0 ^= v0.x ^ v0.y ^ v0.z ^ v0.w;
    acc1 ^= v1.x ^ v1.y ^ v1.z ^ v1.w;
    acc2 ^= v2.x ^ v2.y ^ v2.z ^ v2.w;
    acc3 ^= v3.x ^ v3.y ^ v3.z ^ v3.w;
}
for (; i < end; i += stride) {
    const uint4 v = src[i * uint(STRIDE)];
    acc0 ^= v.x ^ v.y ^ v.z ^ v.w;
}
const uint acc = simd_xor((acc0 ^ acc1) ^ (acc2 ^ acc3));
if (thread_index_in_simdgroup == 0u) {
    out[threadgroup_position_in_grid.x * 8u + simdgroup_index_in_threadgroup] = acc;
}
""",
        ensureRowContiguous: false)

    /// Support-ranked multi-row MoE expert SLC pre-load touch kernel: SIMD group 0 masks dead rows
    /// via `predLiveRows`, ranks unique experts by distinct live-row support (router-rank + row-0
    /// tiebreak), selects top `N_EXP` via `simd_max`, and streams all 256 threads at cache-line stride.
    fileprivate static let slcTouchExpertsRankedKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_slc_touch_experts_ranked",
        inputNames: ["weights", "predIds", "predLiveRows", "orderDep"],
        outputNames: ["out"],
        source: """
(void)orderDep;
const device uint4* base = (const device uint4*)weights;
const uint tid = thread_index_in_threadgroup;
const uint gid = thread_position_in_grid.x;
const uint stride = threads_per_grid.x;
const uint s2 = stride * 2u, s3 = stride * 3u, s4 = stride * 4u;
threadgroup uint tg_eid[32];
threadgroup uint tg_uniq[33];
if (tid < 32u) {
    const uint activeLen = min(uint(PRED_LEN >> 3), uint(max(1, predLiveRows[0]))) * 8u;
    const uint my_eid = (tid < activeLen) ? min(uint(predIds[tid]), uint(NUM_EXPERTS - 1)) : 0xFFFFu;
    tg_eid[tid] = my_eid;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint my_key = 0u;
    if (tid < activeLen) {
        uint rmask = 0u, best_k = 7u, rbonus = 0u, first_j = 32u, first_r = 3u;
        for (uint j = 0u; j < activeLen; j++) {
            if (tg_eid[j] == my_eid) {
                const uint jr = j >> 3u, jk = j & 7u;
                rmask |= (1u << jr);
                if (jk < best_k) best_k = jk;
                rbonus += (8u - jk);
                if (first_j == 32u) { first_j = j; first_r = jr; }
            }
        }
        if (first_j == tid) {
            const uint sup = uint(popcount(rmask));
            const uint score = (sup << 16u) | ((7u - best_k) << 8u)
                | (min(rbonus, 31u) << 3u) | (3u - first_r);
            my_key = (score << 5u) | (31u - tid);
        }
    }
    uint count = 0u;
    for (uint sel = 0u; sel < uint(N_EXP); sel++) {
        const uint top_key = simd_max(my_key);
        if (top_key == 0u) break;
        const uint win_lane = 31u - (top_key & 31u);
        const uint win_eid = simd_shuffle(my_eid, ushort(win_lane));
        if (tid == 0u) tg_uniq[sel] = win_eid;
        if (tid == win_lane) my_key = 0u;
        count = sel + 1u;
    }
    if (tid == 0u) tg_uniq[32] = count;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
const uint count = tg_uniq[32];
for (uint e = 0u; e < count; e++) {
    const device uint4* src = base + size_t(tg_uniq[e]) * size_t(EXP_V4);
    uint i = gid;
    for (; i + s3 < uint(STEPS_PER_EXP); i += s4) {
        const uint4 v0 = src[i * uint(STRIDE)];
        const uint4 v1 = src[(i + stride) * uint(STRIDE)];
        const uint4 v2 = src[(i + s2) * uint(STRIDE)];
        const uint4 v3 = src[(i + s3) * uint(STRIDE)];
        acc0 ^= v0.x ^ v0.y ^ v0.z ^ v0.w;
        acc1 ^= v1.x ^ v1.y ^ v1.z ^ v1.w;
        acc2 ^= v2.x ^ v2.y ^ v2.z ^ v2.w;
        acc3 ^= v3.x ^ v3.y ^ v3.z ^ v3.w;
    }
    for (; i < uint(STEPS_PER_EXP); i += stride) {
        const uint4 v = src[i * uint(STRIDE)];
        acc0 ^= v.x ^ v.y ^ v.z ^ v.w;
    }
}
const uint acc = simd_xor((acc0 ^ acc1) ^ (acc2 ^ acc3));
if (thread_index_in_simdgroup == 0u) {
    out[threadgroup_position_in_grid.x * 8u + simdgroup_index_in_threadgroup] = acc;
}
""",
        ensureRowContiguous: false)

    /// Fused `outputGate` + coded BF16 `oProj` for `1 ... 8` rows (`NR = 2, PF = 2`, 144 TGs for N=2304;
    /// `SHUF = true` for `1...4` rows at 56 GPR g17s / 50 GPR g15d, direct for `5...8` rows at 57 GPR, 0 B spill).
    fileprivate static let outputGateSegmentedKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_output_gate_product",
        inputNames: ["att", "prod", "packed", "esc", "offs", "liveRows"],
        outputNames: ["out"],
        source: """
constexpr int NSB = K / 32;
constexpr bool EVEN16 = (N % 16 == 0);
const uint lane = thread_index_in_simdgroup;
const int ks = int(simdgroup_index_in_threadgroup), count = att_shape[0];
const int lr = min(count, max(1, liveRows[0]));
const int first0 = int(threadgroup_position_in_grid.x) * 16;
const int first1 = first0 + 8;
const bool has1 = EVEN16 || (first1 < N);
const int nb0 = EVEN16 ? first0 : min(first0, N - 8);
const int nb1 = has1 ? (EVEN16 ? first1 : min(first1, N - 8)) : nb0;
const int qid = int(lane) / 4, fm = (qid & 4) + ((int(lane) / 2) % 4), fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
const uint sh = (fm & 1) ? 16u : 0u;
const int sub = fn / 2;
const uint xoff = uint((fm / 2) * 8);
const uint myR = uint(min(sub, lr - 1)), baseLane = lane & ~9u;
const uint aBase = myR * uint(K) + xoff;
const uint pBase = myR * uint(PNTOT) + uint(GO) + xoff;
const uint r0 = uint(min(fn, lr - 1)), r1 = uint(min(fn + 1, lr - 1));
const uint src01 = uint(bytes_shuf_lane(baseLane, int(r0)))
    | (uint(bytes_shuf_lane(baseLane, int(r1))) << 16);
const uint wrow0 = uint(nb0 + fm);
const uint rowDelta = uint(nb1 - nb0);
const uint sbDelta = rowDelta * uint(NSB * 12);
const uint sbBase = wrow0 * uint(NSB * 12) + uint(sub * 2);
const uint cOff = 8u - uint(sub);
threadgroup float buf[SK * 128];
simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
if (ks < NSB) {
    const uint sbInit = sbBase + uint(ks) * 12u;
    uint2 s0 = *((const device uint2*)(packed + sbInit));
    uint c0 = packed[sbInit + cOff];
    uint2 s1 = *((const device uint2*)(packed + sbInit + sbDelta));
    uint c1 = packed[sbInit + sbDelta + cOff];
    if constexpr (SHUF) {
        #pragma clang loop unroll(disable)
        for (int s = ks; s < NSB; s += SK) {
            const uint kOff = uint(s) * 32u;
            const bfloat4 ab = as_type<bfloat4>(ushort4((*((const device uint4*)(att + aBase + kOff))) >> sh));
            const bfloat4 gb = as_type<bfloat4>(ushort4((*((const device uint4*)(prod + pBase + kOff))) >> sh));
            uint2 ns0, ns1; uint nc0 = 0u, nc1 = 0u;
            const int sn = s + SK;
            if (sn < NSB) {
                const uint sbn = sbBase + uint(sn) * 12u;
                ns0 = *((const device uint2*)(packed + sbn)); nc0 = packed[sbn + cOff];
                ns1 = *((const device uint2*)(packed + sbn + sbDelta)); nc1 = packed[sbn + sbDelta + cOff];
            }
            const uint2 g2 = as_type<uint2>(bfloat4(
                bfloat(float(ab.x) * ink2_sigmoid(float(gb.x))), bfloat(float(ab.y) * ink2_sigmoid(float(gb.y))),
                bfloat(float(ab.z) * ink2_sigmoid(float(gb.z))), bfloat(float(ab.w) * ink2_sigmoid(float(gb.w)))));
            const ushort s0L = ushort(src01), s1L = ushort(src01 >> 16);
            const bfloat4 ub = as_type<bfloat4>(uint2(simd_shuffle(g2.x, s0L), simd_shuffle(g2.y, s0L)));
            const bfloat4 vb = as_type<bfloat4>(uint2(simd_shuffle(g2.x, s1L), simd_shuffle(g2.y, s1L)));
            bytes_decode_mma_2x4_bf16(acc0, acc1, s0, c0, s1, c1, esc, offs, wrow0, wrow0 + rowDelta, s * 32 + sub * 8, uint(BASE), ub, vb);
            s0 = ns0; c0 = nc0; s1 = ns1; c1 = nc1;
        }
    } else {
        const bool sameR = (r1 == r0);
        const uint a0Base = r0 * uint(K) + xoff, a1Base = r1 * uint(K) + xoff;
        const uint p0Base = r0 * uint(PNTOT) + uint(GO) + xoff, p1Base = r1 * uint(PNTOT) + uint(GO) + xoff;
        #pragma clang loop unroll(disable)
        for (int s = ks; s < NSB; s += SK) {
            const uint kOff = uint(s) * 32u;
            const bfloat4 a0 = as_type<bfloat4>(ushort4((*((const device uint4*)(att + a0Base + kOff))) >> sh));
            const bfloat4 g0 = as_type<bfloat4>(ushort4((*((const device uint4*)(prod + p0Base + kOff))) >> sh));
            uint2 ns0, ns1; uint nc0 = 0u, nc1 = 0u;
            const int sn = s + SK;
            if (sn < NSB) {
                const uint sbn = sbBase + uint(sn) * 12u;
                ns0 = *((const device uint2*)(packed + sbn)); nc0 = packed[sbn + cOff];
                ns1 = *((const device uint2*)(packed + sbn + sbDelta)); nc1 = packed[sbn + sbDelta + cOff];
            }
            const bfloat4 ub = bfloat4(
                bfloat(float(a0.x) * ink2_sigmoid(float(g0.x))), bfloat(float(a0.y) * ink2_sigmoid(float(g0.y))),
                bfloat(float(a0.z) * ink2_sigmoid(float(g0.z))), bfloat(float(a0.w) * ink2_sigmoid(float(g0.w))));
            bfloat4 vb;
            if (sameR) {
                vb = ub;
            } else {
                const bfloat4 a1 = as_type<bfloat4>(ushort4((*((const device uint4*)(att + a1Base + kOff))) >> sh));
                const bfloat4 g1 = as_type<bfloat4>(ushort4((*((const device uint4*)(prod + p1Base + kOff))) >> sh));
                vb = bfloat4(
                    bfloat(float(a1.x) * ink2_sigmoid(float(g1.x))), bfloat(float(a1.y) * ink2_sigmoid(float(g1.y))),
                    bfloat(float(a1.z) * ink2_sigmoid(float(g1.z))), bfloat(float(a1.w) * ink2_sigmoid(float(g1.w))));
            }
            bytes_decode_mma_2x4_bf16(acc0, acc1, s0, c0, s1, c1, esc, offs, wrow0, wrow0 + rowDelta, s * 32 + sub * 8, uint(BASE), ub, vb);
            s0 = ns0; c0 = nc0; s1 = ns1; c1 = nc1;
        }
    }
}
threadgroup float* mine0 = buf + ks * 128;
simdgroup_store(acc0, mine0, 8); simdgroup_store(acc1, mine0 + 64, 8);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int e = int(thread_index_in_threadgroup); e < 128; e += int(threads_per_threadgroup.x)) {
    const int h = e >> 6, le = e & 63, nl = le % 8, c = le / 8;
    if (c >= lr || (h == 1 && !has1)) continue;
    const int first = h == 0 ? first0 : first1, nb = h == 0 ? nb0 : nb1, n = nb + nl;
    if (!EVEN16 && (n < first || n >= N)) continue;
    const int at = h * 64 + nl * 8 + c;
    float v = buf[at]; for (int s = 1; s < SK; s++) v += buf[s * 128 + at];
    out[size_t(c) * N + n] = static_cast<OT>(v);
}
""",
        header: transformedHeader)

    /// Fused `outputGate` + coded BF16 `oProj` + 0-ULP `postAttnConv` (`KS = 4`) + residual add
    /// + conv-state capture for `1 ... 8` rows (`NR = 1, 2 PF=2, 3`; `liveRows`-aware; 0 B spill
    /// on `applegpu_g17s`, zero-copy strided `ap`, zero `coherent`/atomics/`seq_cst`).
    fileprivate static let oProjPostAttnConvKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_oproj_post_attn_conv",
        inputNames: ["att", "prod", "packed", "esc", "offs", "ap", "cw", "hid", "lp", "liveRows"],
        outputNames: ["res", "an"],
        source: """
constexpr int NSB = K / 32;
const uint lane = thread_index_in_simdgroup;
const int ks = int(simdgroup_index_in_threadgroup), count = att_shape[0];
const int lr = min(count, max(1, liveRows[0]));
const int first0 = int(threadgroup_position_in_grid.x) * (8 * NR);
const int qid = int(lane) / 4, fm = (qid & 4) + ((int(lane) / 2) % 4), fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
const uint sh = (fm & 1) ? 16u : 0u;
const int sub = fn / 2;
const uint xoff = uint((fm / 2) * 8);
const uint myR = uint(min(sub, lr - 1)), baseLane = lane & ~9u;
const uint aBase = myR * uint(K) + xoff;
const uint pBase = myR * uint(PNTOT) + uint(GO) + xoff;
const uint r0 = uint(min(fn, lr - 1)), r1 = uint(min(fn + 1, lr - 1));
const bool sameR = (r1 == r0);
const uint a0Base = r0 * uint(K) + xoff, a1Base = r1 * uint(K) + xoff;
const uint p0Base = r0 * uint(PNTOT) + uint(GO) + xoff, p1Base = r1 * uint(PNTOT) + uint(GO) + xoff;
const uint src01 = uint(bytes_shuf_lane(baseLane, int(r0)))
    | (uint(bytes_shuf_lane(baseLane, int(r1))) << 16);
const uint wrow0 = uint(first0 + fm);
const uint sbDelta = uint(8 * NSB * 12), sbBase = wrow0 * uint(NSB * 12) + uint(sub * 2), cOff = 8u - uint(sub);
threadgroup float buf[SK * 64 * NR];
if constexpr (NR == 3) {
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma clang loop unroll(disable)
    for (int s = ks; s < NSB; s += SK) {
        const uint sb0 = sbBase + uint(s) * 12u;
        uint2 s0 = *((const device uint2*)(packed + sb0)); uint c0 = packed[sb0 + cOff];
        uint2 s1 = *((const device uint2*)(packed + sb0 + sbDelta)); uint c1 = packed[sb0 + sbDelta + cOff];
        bfloat4 ub, vb;
        bytes_load_og_bf16<SHUF, PREGATED>(att, prod, aBase, pBase, a0Base, a1Base, p0Base, p1Base, sameR, sh, src01, s, ub, vb);
        const int k0 = s * 32 + sub * 8;
        bytes_decode_mma_4x_bf16(acc0, s0, c0, esc, offs, wrow0, k0, uint(BASE), ub, vb);
        s0 = *((const device uint2*)(packed + sb0 + 2u * sbDelta)); c0 = packed[sb0 + 2u * sbDelta + cOff];
        bytes_decode_mma_4x_bf16(acc1, s1, c1, esc, offs, wrow0 + 8u, k0, uint(BASE), ub, vb);
        bytes_decode_mma_4x_bf16(acc2, s0, c0, esc, offs, wrow0 + 16u, k0, uint(BASE), ub, vb);
    }
    threadgroup float* mine = buf + ks * 192;
    simdgroup_store(acc0, mine, 8); simdgroup_store(acc1, mine + 64, 8); simdgroup_store(acc2, mine + 128, 8);
} else if constexpr (NR == 2) {
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    if (ks < NSB) {
        const uint sbInit = sbBase + uint(ks) * 12u;
        uint2 s0 = *((const device uint2*)(packed + sbInit)); uint c0 = packed[sbInit + cOff];
        uint2 s1 = *((const device uint2*)(packed + sbInit + sbDelta)); uint c1 = packed[sbInit + sbDelta + cOff];
        #pragma clang loop unroll(disable)
        for (int s = ks; s < NSB; s += SK) {
            uint2 ns0 = uint2(0u), ns1 = uint2(0u); uint nc0 = 0u, nc1 = 0u;
            const int sn = s + SK;
            if (sn < NSB) {
                const uint sbn = sbBase + uint(sn) * 12u;
                ns0 = *((const device uint2*)(packed + sbn)); nc0 = packed[sbn + cOff];
                ns1 = *((const device uint2*)(packed + sbn + sbDelta)); nc1 = packed[sbn + sbDelta + cOff];
            }
            bfloat4 ub, vb;
            bytes_load_og_bf16<SHUF, PREGATED>(att, prod, aBase, pBase, a0Base, a1Base, p0Base, p1Base, sameR, sh, src01, s, ub, vb);
            bytes_decode_mma_2x4_bf16(acc0, acc1, s0, c0, s1, c1, esc, offs, wrow0, wrow0 + 8u, s * 32 + sub * 8, uint(BASE), ub, vb);
            s0 = ns0; c0 = nc0; s1 = ns1; c1 = nc1;
        }
    }
    threadgroup float* mine = buf + ks * 128;
    simdgroup_store(acc0, mine, 8); simdgroup_store(acc1, mine + 64, 8);
} else {
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma clang loop unroll(disable)
    for (int s = ks; s < NSB; s += SK) {
        const uint sb0 = sbBase + uint(s) * 12u;
        const uint2 s0 = *((const device uint2*)(packed + sb0)); const uint c0 = packed[sb0 + cOff];
        bfloat4 ub, vb;
        bytes_load_og_bf16<SHUF, PREGATED>(att, prod, aBase, pBase, a0Base, a1Base, p0Base, p1Base, sameR, sh, src01, s, ub, vb);
        bytes_decode_mma_4x_bf16(acc0, s0, c0, esc, offs, wrow0, s * 32 + sub * 8, uint(BASE), ub, vb);
    }
    simdgroup_store(acc0, buf + ks * 64, 8);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const int tid = int(thread_index_in_threadgroup);
if constexpr (PAREPI) {
    // PAREPI: one thread per (live row, output) instead of one thread per output walking the
    // live rows one after another. A row's conv inputs are the conv state or the earlier rows'
    // h3, each the same fixed-order sum of the same SK partials, so each thread re-sums the (at
    // most three) earlier rows it needs: same sums, same conv chain, same stores, same bits.
    constexpr int NC = 8 * NR;
    if (tid < NC * lr) {
        const int r = tid / NC, cl = tid - r * NC;
        const int h = cl >> 3, nl = cl & 7, n = first0 + cl;
        const int L = LC > 0 ? LC : int(lp[0]);
        const bool sib = (L == 3) && (lp[1] != 0.0f);
        const int b = LC == 1 ? r : (r / L);
        const int t = LC == 1 ? 0 : (r % L);
        const int stride = 64 * NR, baseAt = h * 64 + nl * 8;
        const float4 c4 = ((const device float4*)cw)[n];
        const float norm = 1.0f / metal::precise::sqrt(5.0f);
        const float hv = BOUNDARY ? 0.0f : float(hid[size_t(r) * N + n]);
        const int64_t aps0 = ap_strides[0], aps1 = ap_strides[1], aps2 = ap_strides[2];
        const int64_t eb = b * aps0 + int64_t(n) * aps2;
        // The batch's sequence is [ap0, ap1, ap2, h3(row b*L), h3(row b*L + 1), ...]; row t
        // convolves entries q0 .. q0 + 2 with its own h3: q0 = t, or 1 for a sibling third row
        // (the state after the batch's first row), as the record's shift and sibling copies do.
        const int q0 = (sib && t == 2) ? 1 : t;
        bfloat hh[3];
        #pragma unroll
        for (int j = 0; j < 3; j++) {
            const int q = q0 + j;
            if (q < 3) {
                hh[j] = ap[eb + q * aps1];
            } else {
                const int atq = baseAt + (r - t) + (q - 3);
                float vq = buf[atq];
                for (int s = 1; s < SK; s++) vq += buf[s * stride + atq];
                hh[j] = static_cast<bfloat>(vq);
            }
        }
        const int at = baseAt + r;
        float v = buf[at];
        for (int s = 1; s < SK; s++) v += buf[s * stride + at];
        const bfloat h3 = static_cast<bfloat>(v);
        float acc = fma(float(hh[0]), c4.x, 0.0f);
        acc = fma(float(hh[1]), c4.y, acc);
        acc = fma(float(hh[2]), c4.z, acc);
        const float now = float(h3);
        acc = fma(now, c4.w, acc);
        float y = (acc + now) * norm;
        if constexpr (RR) { y = float(static_cast<bfloat>(y)); }
        res[size_t(r) * N + n] = BOUNDARY ? y : hv + y;
        if (CAP || t == L - 1) {
            const size_t base = size_t(CAP ? r : b) * 3;
            an[(base + 0) * N + n] = hh[1];
            an[(base + 1) * N + n] = hh[2];
            an[(base + 2) * N + n] = h3;
        }
    }
} else if (tid < 8 * NR) {
    const int h = tid >> 3, nl = tid & 7, n = first0 + tid;
    const float4 c4 = ((const device float4*)cw)[n];
    const float norm = 1.0f / metal::precise::sqrt(5.0f);
    const int L = LC > 0 ? LC : int(lp[0]);
    const bool sib = (L == 3) && (lp[1] != 0.0f);
    const int64_t aps0 = ap_strides[0], aps1 = ap_strides[1], aps2 = ap_strides[2];
    const int stride = 64 * NR, baseAt = h * 64 + nl * 8;
    bfloat h0 = bfloat(0), h1 = bfloat(0), h2 = bfloat(0);
    bfloat sh0 = bfloat(0), sh1 = bfloat(0), sh2 = bfloat(0);
    for (int r = 0; r < lr; r++) {
        const int b = LC == 1 ? r : (r / L);
        const int t = LC == 1 ? 0 : (r % L);
        if (t == 0) {
            const int64_t eb = b * aps0 + int64_t(n) * aps2;
            h0 = ap[eb]; h1 = ap[eb + aps1]; h2 = ap[eb + 2 * aps1];
        } else if (sib && t == 2) {
            h0 = sh0; h1 = sh1; h2 = sh2;
        }
        const int at = baseAt + r;
        float v = buf[at];
        for (int s = 1; s < SK; s++) v += buf[s * stride + at];
        const bfloat h3 = static_cast<bfloat>(v);
        float acc = fma(float(h0), c4.x, 0.0f);
        acc = fma(float(h1), c4.y, acc);
        acc = fma(float(h2), c4.z, acc);
        const float now = float(h3);
        acc = fma(now, c4.w, acc);
        float y = (acc + now) * norm;
        if constexpr (RR) { y = float(static_cast<bfloat>(y)); }
        res[size_t(r) * N + n] = BOUNDARY ? y : float(hid[size_t(r) * N + n]) + y;
        if (CAP || t == L - 1) {
            const size_t base = size_t(CAP ? r : b) * 3;
            an[(base + 0) * N + n] = h1;
            an[(base + 1) * N + n] = h2;
            an[(base + 2) * N + n] = h3;
        }
        h0 = h1; h1 = h2; h2 = h3;
        if (sib && t == 0) { sh0 = h0; sh1 = h1; sh2 = h2; }
    }
}
""",
        header: transformedHeader,
        ensureRowContiguous: false)

    fileprivate static let oProjPostAttnConvPreSource = """
constexpr int NSB = K / 32;
constexpr uint B2 = (uint(BASE) * 0x10001u) << 7;
const uint lane = thread_index_in_simdgroup;
const int ks = int(simdgroup_index_in_threadgroup), count = PREPACKED ? prod_shape[0] : att_shape[0];
const int lr = min(count, max(1, liveRows[0]));
const int gtile = int(threadgroup_position_in_grid.x);
const int first0 = gtile * 16;
const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = ((qid & 2u) << 1) + ((lane & 1u) << 1);
const uint sub = fn >> 1;
const uint wrow0 = uint(first0) + fm;
uint4 record = uint4(0u);
uint em;
if constexpr (CACHE_EXP) {
    record = ((const device uint4*)escMask)[gtile * SK + ks];
    em = COMPACT ? (record.x & 0x00ffffffu) : record.x;
} else {
    em = escMask[gtile * SK + ks];
}
threadgroup float buf[SK * 128];
// OHOIST: the epilogue's conv weights, residual and conv-state reads, issued before the K loop.
float4 oh_c4 = float4(0.0f);
float oh_hv = 0.0f;
bfloat oh_hh[3] = {bfloat(0), bfloat(0), bfloat(0)};
if constexpr (PAREPI && OHOIST) {
    const int tid0 = int(thread_index_in_threadgroup);
    if (tid0 < 16 * lr) {
        const int r = tid0 / 16, n = first0 + (tid0 - r * 16);
        const int L = LC > 0 ? LC : int(lp[0]);
        const bool sib = (L == 3) && (lp[1] != 0.0f);
        const int b = LC == 1 ? r : (r / L);
        const int t = LC == 1 ? 0 : (r % L);
        oh_c4 = ((const device float4*)cw)[n];
        oh_hv = BOUNDARY ? 0.0f : float(hid[size_t(r) * N + n]);
        const int64_t eb = b * ap_strides[0] + int64_t(n) * ap_strides[2];
        const int q0 = (sib && t == 2) ? 1 : t;
        #pragma unroll
        for (int j = 0; j < 3; j++) {
            if (q0 + j < 3) oh_hh[j] = ap[eb + (q0 + j) * ap_strides[1]];
        }
    }
}
simdgroup_float8x8 a0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_float8x8 a1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
if constexpr (COMPACT) {
    if (ks < NSB) {
        const device uint* tp = packed + size_t(gtile) * NSB * 192u;
        if constexpr (PREPACKED) {
            const device uint4* pairAtt = (const device uint4*)(att + (fn != 0u ? 2u * uint(K) : 0u))
                + uint(ks) * 8u + fm;
            #pragma clang loop unroll(disable)
            for (int s = ks; s < NSB; s += SK) {
                bytes_cp_data cur = bytes_cp_load<COMPACT, NSB>(tp, uint(s), lane, em, record.x >> 24u);
                const uint4 xy = *pairAtt; pairAtt += SK * 8u;
                const bfloat4 ub = as_type<bfloat4>(ushort4(xy));
                const bfloat4 vb = as_type<bfloat4>(ushort4(xy >> 16u));
                bytes_cp_mma(a0, a1, cur, (em & 1u) != 0u, esc, offs, wrow0, 8u, uint(s) * 32u + sub * 8u, B2, ub, vb, record, uint(s) / uint(SK));
                em >>= 1;
            }
        } else {
            const uint sh = (fm & 1u) ? 16u : 0u;
            const uint xoff = (fm >> 1) * 8u;
            const uint myR = min(sub, uint(lr - 1)), baseLane = lane & ~9u;
            const uint aBase = myR * uint(K) + xoff;
            const uint pBase = myR * uint(PNTOT) + uint(GO) + xoff;
            const uint r0 = min(fn, uint(lr - 1)), r1 = min(fn + 1u, uint(lr - 1));
            const bool sameR = (r1 == r0);
            const uint a0Base = r0 * uint(K) + xoff, a1Base = r1 * uint(K) + xoff;
            const uint p0Base = r0 * uint(PNTOT) + uint(GO) + xoff, p1Base = r1 * uint(PNTOT) + uint(GO) + xoff;
            const uint src01 = uint(bytes_shuf_lane(baseLane, int(r0)))
                | (uint(bytes_shuf_lane(baseLane, int(r1))) << 16);
            #pragma clang loop unroll(disable)
            for (int s = ks; s < NSB; s += SK) {
                bytes_cp_data cur = bytes_cp_load<COMPACT, NSB>(tp, uint(s), lane, em, record.x >> 24u);
                bfloat4 ub, vb;
                bytes_load_og_bf16<SHUF, PREGATED>(att, prod, aBase, pBase, a0Base, a1Base, p0Base, p1Base, sameR, sh, src01, s, ub, vb);
                bytes_cp_mma(a0, a1, cur, (em & 1u) != 0u, esc, offs, wrow0, 8u, uint(s) * 32u + sub * 8u, B2, ub, vb, record, uint(s) / uint(SK));
                em >>= 1;
            }
        }
    }
} else {
    if (ks < NSB) {
        const device uint* tp = packed + (size_t(gtile) * NSB + ks) * 192u;
        uint4 wA = ((const device uint4*)tp)[lane];
        uint2 wB = ((const device uint2*)(tp + 128u))[lane];
        if constexpr (PREPACKED) {
            const device uint4* pairAtt = (const device uint4*)(att + (fn != 0u ? 2u * uint(K) : 0u))
                + uint(ks) * 8u + fm;
            #pragma clang loop unroll(disable)
            for (int s = ks; s < NSB; s += SK) {
                uint4 nA = uint4(0u); uint2 nB = uint2(0u);
                if (s + SK < NSB) {
                    tp += SK * 192u;
                    nA = ((const device uint4*)tp)[lane];
                    nB = ((const device uint2*)(tp + 128u))[lane];
                }
                const uint4 xy = *pairAtt; pairAtt += SK * 8u;
                const bfloat4 ub = as_type<bfloat4>(ushort4(xy));
                const bfloat4 vb = as_type<bfloat4>(ushort4(xy >> 16u));
                bytes_pre_mma_2x<CACHE_EXP, SK>(a0, a1, wA, wB, em, esc, offs, wrow0, 8u, uint(s) * 32u + sub * 8u, B2, ub, vb, record, uint(s));
                wA = nA; wB = nB; em >>= 1;
            }
        } else {
            const uint sh = (fm & 1u) ? 16u : 0u;
            const uint xoff = (fm >> 1) * 8u;
            const uint myR = min(sub, uint(lr - 1)), baseLane = lane & ~9u;
            const uint aBase = myR * uint(K) + xoff;
            const uint pBase = myR * uint(PNTOT) + uint(GO) + xoff;
            const uint r0 = min(fn, uint(lr - 1)), r1 = min(fn + 1u, uint(lr - 1));
            const bool sameR = (r1 == r0);
            const uint a0Base = r0 * uint(K) + xoff, a1Base = r1 * uint(K) + xoff;
            const uint p0Base = r0 * uint(PNTOT) + uint(GO) + xoff, p1Base = r1 * uint(PNTOT) + uint(GO) + xoff;
            const uint src01 = uint(bytes_shuf_lane(baseLane, int(r0)))
                | (uint(bytes_shuf_lane(baseLane, int(r1))) << 16);
            #pragma clang loop unroll(disable)
            for (int s = ks; s < NSB; s += SK) {
                uint4 nA = uint4(0u); uint2 nB = uint2(0u);
                if (s + SK < NSB) {
                    tp += SK * 192u;
                    nA = ((const device uint4*)tp)[lane];
                    nB = ((const device uint2*)(tp + 128u))[lane];
                }
                bfloat4 ub, vb;
                bytes_load_og_bf16<SHUF, PREGATED>(att, prod, aBase, pBase, a0Base, a1Base, p0Base, p1Base, sameR, sh, src01, s, ub, vb);
                bytes_pre_mma_2x<CACHE_EXP, SK>(a0, a1, wA, wB, em, esc, offs, wrow0, 8u, uint(s) * 32u + sub * 8u, B2, ub, vb, record, uint(s));
                wA = nA; wB = nB; em >>= 1;
            }
        }
    }
}
threadgroup float* mine = buf + ks * 128;
simdgroup_store(a0, mine, 8); simdgroup_store(a1, mine + 64, 8);
threadgroup_barrier(mem_flags::mem_threadgroup);
const int tid = int(thread_index_in_threadgroup);
if constexpr (PAREPI) {
    constexpr int NC = 16;
    if (tid < NC * lr) {
        const int r = tid / NC, cl = tid - r * NC;
        const int h = cl >> 3, nl = cl & 7, n = first0 + cl;
        const int L = LC > 0 ? LC : int(lp[0]);
        const bool sib = (L == 3) && (lp[1] != 0.0f);
        const int b = LC == 1 ? r : (r / L);
        const int t = LC == 1 ? 0 : (r % L);
        const int baseAt = h * 64 + nl * 8;
        const float4 c4 = OHOIST ? oh_c4 : ((const device float4*)cw)[n];
        const float norm = 1.0f / metal::precise::sqrt(5.0f);
        const float hv = OHOIST ? oh_hv : (BOUNDARY ? 0.0f : float(hid[size_t(r) * N + n]));
        const int64_t aps0 = ap_strides[0], aps1 = ap_strides[1], aps2 = ap_strides[2];
        const int64_t eb = b * aps0 + int64_t(n) * aps2;
        const int q0 = (sib && t == 2) ? 1 : t;
        bfloat hh[3];
        #pragma unroll
        for (int j = 0; j < 3; j++) {
            const int q = q0 + j;
            if (q < 3) {
                hh[j] = OHOIST ? oh_hh[j] : ap[eb + q * aps1];
            } else {
                const int atq = baseAt + (r - t) + (q - 3);
                float vq = buf[atq];
                for (int s = 1; s < SK; s++) vq += buf[s * 128 + atq];
                hh[j] = static_cast<bfloat>(vq);
            }
        }
        const int at = baseAt + r;
        float v = buf[at];
        for (int s = 1; s < SK; s++) v += buf[s * 128 + at];
        const bfloat h3 = static_cast<bfloat>(v);
        float acc = fma(float(hh[0]), c4.x, 0.0f);
        acc = fma(float(hh[1]), c4.y, acc);
        acc = fma(float(hh[2]), c4.z, acc);
        const float now = float(h3);
        acc = fma(now, c4.w, acc);
        float y = (acc + now) * norm;
        if constexpr (RR) { y = float(static_cast<bfloat>(y)); }
        res[size_t(r) * N + n] = BOUNDARY ? y : hv + y;
        if (CAP || t == L - 1) {
            const size_t base = size_t(CAP ? r : b) * 3;
            an[(base + 0) * N + n] = hh[1];
            an[(base + 1) * N + n] = hh[2];
            an[(base + 2) * N + n] = h3;
        }
    }
} else if (tid < 16) {
    const int h = tid >> 3, nl = tid & 7, n = first0 + tid;
    const float4 c4 = ((const device float4*)cw)[n];
    const float norm = 1.0f / metal::precise::sqrt(5.0f);
    const int L = LC > 0 ? LC : int(lp[0]);
    const bool sib = (L == 3) && (lp[1] != 0.0f);
    const int64_t aps0 = ap_strides[0], aps1 = ap_strides[1], aps2 = ap_strides[2];
    const int baseAt = h * 64 + nl * 8;
    bfloat h0 = bfloat(0), h1 = bfloat(0), h2 = bfloat(0);
    bfloat sh0 = bfloat(0), sh1 = bfloat(0), sh2 = bfloat(0);
    for (int r = 0; r < lr; r++) {
        const int b = LC == 1 ? r : (r / L);
        const int t = LC == 1 ? 0 : (r % L);
        if (t == 0) {
            const int64_t eb = b * aps0 + int64_t(n) * aps2;
            h0 = ap[eb]; h1 = ap[eb + aps1]; h2 = ap[eb + 2 * aps1];
        } else if (sib && t == 2) {
            h0 = sh0; h1 = sh1; h2 = sh2;
        }
        const int at = baseAt + r;
        float v = buf[at];
        for (int s = 1; s < SK; s++) v += buf[s * 128 + at];
        const bfloat h3 = static_cast<bfloat>(v);
        float acc = fma(float(h0), c4.x, 0.0f);
        acc = fma(float(h1), c4.y, acc);
        acc = fma(float(h2), c4.z, acc);
        const float now = float(h3);
        acc = fma(now, c4.w, acc);
        float y = (acc + now) * norm;
        if constexpr (RR) { y = float(static_cast<bfloat>(y)); }
        res[size_t(r) * N + n] = BOUNDARY ? y : float(hid[size_t(r) * N + n]) + y;
        if (CAP || t == L - 1) {
            const size_t base = size_t(CAP ? r : b) * 3;
            an[(base + 0) * N + n] = h1;
            an[(base + 1) * N + n] = h2;
            an[(base + 2) * N + n] = h3;
        }
        h0 = h1; h1 = h2; h2 = h3;
        if (sib && t == 0) { sh0 = h0; sh1 = h1; sh2 = h2; }
    }
}
"""

    /// Tile-interleaved NR=2 PF=1 Pre-Add `oProjPostAttnConv` (`uint4+uint2` coalesced stream,
    /// uniform `escMask` skipping `simd_any`, 0-ULP identical to `oProjPostAttnConvKernel`).
    fileprivate static let oProjPostAttnConvPreKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_oproj_post_attn_conv_pre",
        inputNames: ["att", "prod", "packed", "esc", "offs", "escMask", "ap", "cw", "hid", "lp", "liveRows"],
        outputNames: ["res", "an"],
        source: oProjPostAttnConvPreSource,
        header: transformedHeader,
        ensureRowContiguous: false)

    /// Identical to `oProjPostAttnConvPreKernel` with an unused `slcDep` binding to anchor a
    /// concurrent `slcTouchKernel` launch in MLX's scheduler (0 extra instructions, 0-ULP).
    fileprivate static let oProjPostAttnConvPreTouchKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_oproj_post_attn_conv_pre_touch",
        inputNames: ["att", "prod", "packed", "esc", "offs", "escMask", "ap", "cw", "hid", "lp", "liveRows", "slcDep"],
        outputNames: ["res", "an"],
        source: "(void)slcDep;\n" + oProjPostAttnConvPreSource,
        header: transformedHeader,
        ensureRowContiguous: false)

    /// One-row split-K segmented GEMV reading a concatenated interleaved coded bank: bit-identical
    /// to `Inkling2Kernels.segmentedGemvKernel` (SPLIT=true), reading 75 % of the weight bytes.
    fileprivate static let segmentedGemvKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_segmented_gemv",
        inputNames: ["x0", "x1", "x2", "packed", "esc", "offs"],
        outputNames: ["out"],
        source: """
            const int g0 = int(thread_position_in_grid.x);
            const int sub = g0 % SK;
            const int gid = g0 / SK;
            const bool valid = gid < NTOT;
            const int gcol = valid ? gid : 0;
            int col = gcol;
            const int sizes[8] = {N0, N1, N2, N3, N4, N5, N6, N7};
            const int sources[8] = {X0, X1, X2, X3, X4, X5, X6, X7};
            int seg = 0;
            while (seg < NSEG - 1 && col >= sizes[seg]) {
                col -= sizes[seg];
                seg++;
            }
            const device T* xsel = sources[seg] == 0 ? x0 : sources[seg] == 1 ? x1 : x2;
            const float v = bytes_k4_chain_x<K, SK, BASE>(
                bytes_xl_plain_bf16{xsel}, packed, esc, offs, uint(gcol), sub);
            float total = v;
            for (int i = 1; i < SK; i++) {
                total += simd_shuffle_down(v, ushort(i));
            }
            if (valid && sub == 0) {
                out[gid] = static_cast<OT>(total);
            }
            """,
        header: header)

    /// One-row split-K transformed GEMV (gate tails / output gate) reading an interleaved coded
    /// bank: bit-identical to `Inkling2Kernels.transformedGemvKernel`, reading 75 % of weight bytes.
    fileprivate static let transformedGemvKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_segmented_xgemv",
        inputNames: [
            "vals", "parts", "nw0", "nw1", "nw2", "att", "prod",
            "packed", "esc", "offs", "prm",
        ],
        outputNames: ["out"],
        source: """
            const int g0 = int(thread_position_in_grid.x);
            const int tid = int(thread_index_in_threadgroup);
            const int sub = g0 % SK;
            const int gid = g0 / SK;
            const bool valid = gid < NTOT;
            const int gcol = valid ? gid : 0;
            int col = gcol;
            const int sizes[8] = {N0, N1, N2, N3, N4, N5, N6, N7};
            const int sources[8] = {X0, X1, X2, X3, X4, X5, X6, X7};
            int seg = 0;
            while (seg < NSEG - 1 && col >= sizes[seg]) {
                col -= sizes[seg];
                seg++;
            }
            int tgPlane = 0;
            if constexpr (XMODE == 1) {
                const int first = int(threadgroup_position_in_grid.x) * (TG / SK);
                const int last = min(first + TG / SK, NTOT) - 1;
                int lo = -1;
                bool mixed = false;
                int start = 0;
                for (int s = 0; s < NSEG; s++) {
                    const int end = start + sizes[s];
                    if (first < end && last >= start) {
                        if (lo < 0) {
                            lo = sources[s];
                        } else if (sources[s] != lo) {
                            mixed = true;
                        }
                    }
                    start = end;
                }
                tgPlane = mixed ? -1 : lo;
            }
            const int plane = XMODE == 1 ? (tgPlane >= 0 ? tgPlane : sources[seg]) : 0;
            const device NWT* nw = plane == 0 ? nw0 : plane == 1 ? nw1 : nw2;
            float scale = 0.0f;
            if constexpr (XMODE == 1) {
                float t = 0.0f;
                for (int s = 0; s < 32; s++) {
                    t += parts[plane * 32 + s];
                }
                scale = metal::precise::rsqrt(t / float(K) + prm[0]);
            }
            constexpr int KP = K / 32 * (32 + XPAD);
            threadgroup uint4 xs4[STAGE ? (KP * sizeof(T) + 15) / 16 : 1];
            threadgroup T* xs = (threadgroup T*)xs4;
            float v;
            if constexpr (STAGE && XMODE == 2) {
                for (int e = tid * 8; e < K; e += TG * 8) {
                    *((threadgroup uint4*)(xs + e + (e / 32) * XPAD)) =
                        bytes_xl_gate<T>{att, prod + GO}.load8_u4(e);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                v = bytes_k4_chain_x<K, SK, BASE>(
                    bytes_xl_staged_bf16<XPAD>{xs}, packed, esc, offs, uint(gcol), sub);
            } else if constexpr (STAGE && XMODE == 1) {
                const bool useStage = tgPlane >= 0;
                if (useStage) {
                    for (int e = tid * 8; e < K; e += TG * 8) {
                        *((threadgroup uint4*)(xs + e + (e / 32) * XPAD)) =
                            bytes_xl_tail<T, NWT>{vals + size_t(plane) * K, nw, scale}.load8_u4(e);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                v = bytes_k4_chain_x<K, SK, BASE>(
                    bytes_xl_maybe_staged_tail<T, NWT, XPAD>{
                        xs, vals + size_t(plane) * K, nw, scale, useStage},
                    packed, esc, offs, uint(gcol), sub);
            } else if constexpr (XMODE == 1) {
                v = bytes_k4_chain_x<K, SK, BASE>(
                    bytes_xl_tail<T, NWT>{vals + size_t(plane) * K, nw, scale},
                    packed, esc, offs, uint(gcol), sub);
            } else {
                v = bytes_k4_chain_x<K, SK, BASE>(
                    bytes_xl_gate<T>{att, prod + GO}, packed, esc, offs, uint(gcol), sub);
            }
            float total = v;
            for (int i = 1; i < SK; i++) {
                total += simd_shuffle_down(v, ushort(i));
            }
            if (valid && sub == 0) {
                out[gid] = static_cast<OT>(total);
            }
            """,
        header: transformedHeader)

    /// `x . W^T` for `x` `[R, K]` bf16, 1 <= R <= 8, equal to `rowProduct(x, W)` bit for bit.
    public func product(_ x: MLXArray) -> MLXArray {
        precondition(
            x.ndim == 2 && x.dim(1) == columns && x.dtype == .bfloat16
                && (1 ... 8).contains(x.dim(0)),
            "coded rows product needs bf16 [1...8, K]")
        let nsg = Inkling2Kernels.outputSimdgroups(rows)
        let tiles = (rows + 8 * nsg - 1) / (8 * nsg)
        let sk = Inkling2Kernels.splitK(columns)
        let threads = 32 * nsg * sk
        return Self.productKernel(
            [x, packed, escapes, rowOffsets],
            template: [
                ("T", DType.bfloat16), ("N", rows), ("K", columns), ("NSG", nsg), ("SK", sk),
                ("BASE", base),
            ],
            grid: (tiles * threads, 1, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[x.dim(0), rows]], outputDTypes: [.bfloat16])[0]
    }
}

/// Coded projections for row-exact steps of at most `maxRows` rows, keyed by weight identity.
/// Enabled by default (`DARKBLOOM_INKLING2_CODED_PROJECTIONS=0` disables it).
public enum Inkling2BytesProjection {
    public static let maxRows = 8
    public static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_CODED_PROJECTIONS"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    static let tileEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_CODED_TILE"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    /// Pack normalized W3 activations once for the segmented attention projections.
    static var projectionPairsEnabled: Bool { active && segPreEnabled && tileEnabled && pairInputs }
    private static let flatProjectionPairs =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_FLAT_PROJECTION_PAIRS"] != "0"
    private static let pairInputs = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PROJECTION_PAIRS"] != "0"

    /// `DARKBLOOM_INKLING2_SEG_PRE=0` disables tile-interleaved Pre-Add NR=2/PF=1 `segmentedPreKernel`.
    static let segPreEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_SEG_PRE"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    /// `DARKBLOOM_INKLING2_QKV_Q67_ROT=0` disables Q67 sign+mantissa rotation in pre8 pack/unpack
    /// (`rotate(u2 & 0x78007800u, 4u)`, 11->8 ops, 0-ULP, default ON).
    static let qkvQ67RotEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_QKV_Q67_ROT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    /// `DARKBLOOM_INKLING2_CODEC_LOG=1` logs expert codec choices (diagnostics; read by the expert kernels' load path).
    static let codecLogEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_CODEC_LOG"]?
            .lowercased()
        return raw.map { ["1", "true", "on", "yes"].contains($0) } ?? false
    }()
    /// `DARKBLOOM_INKLING2_PREFILL_UNEMBED=0` disables 0-ULP lossless `k4` prefill `lm_head` GEMV.
    static let prefillUnembedEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_UNEMBED"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    @TaskLocal public static var override: Bool? = nil
    public static var active: Bool { override ?? enabled }

    /// Minimum weight elements before a segmented/transformed bank uses coded storage (512 KB raw).
    static let minimumSegmentedElements = 262_144

    /// `DARKBLOOM_INKLING2_OPROJ_POSTATTN=0` disables fused `O-proj + postAttnConv` (default on).
    static let oProjPostAttnEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_OPROJ_POSTATTN"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    @TaskLocal static var oProjPostAttnOverride: Bool? = nil
    static var oProjPostAttnActive: Bool { oProjPostAttnOverride ?? oProjPostAttnEnabled }

    /// `oProjPostAttnConv` epilogue: one thread per (live row, output) instead of one thread per
    /// output walking the live rows in a chain (`DARKBLOOM_INKLING2_OPROJ_PAR_ROWS`, default 1;
    /// 0 = record). Each thread re-sums the earlier rows' partials its conv needs. Same bits.
    static let oProjParallelRows =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_OPROJ_PAR_ROWS"] != "0"
    /// `DARKBLOOM_INKLING2_OPROJ_EPI_HOIST` (default 1): the parallel epilogue's conv weights,
    /// residual and conv-state reads are issued before the K loop. Same values: same bits. 0 = record.
    static let oProjEpilogueHoist =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_OPROJ_EPI_HOIST"] != "0"
    /// Tile output-group multiplier for `oProjPostAttnConv` (`DARKBLOOM_INKLING2_OPROJ_POSTATTN_NR`:
    /// `1`, `2`, or `3` (default)).
    static let oProjPostAttnNR: Int = {
        guard let v = Int(ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_OPROJ_POSTATTN_NR"] ?? ""),
            (1 ... 3).contains(v)
        else { return 3 }
        return v
    }()

    /// `DARKBLOOM_INKLING2_SLC_TOUCH_QKV_MB`: MB of QKV `packedPreTile` to pre-load into SLC
    /// concurrently with the immediately preceding low-occupancy norm/scale kernel (default `3`
    /// when `DARKBLOOM_INKLING2_D7_5 != 0`, else `0`; 0-ULP).
    static let slcTouchQkvMB: Int = {
        if let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_SLC_TOUCH_QKV_MB"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
            let v = Int(raw)
        {
            return max(0, min(v, 32))
        }
        return Inkling2PrefillOpt.d75Enabled ? 3 : 0
    }()

    /// Tile-interleaved NR=2 Pre-Add `oProjPostAttnConv` (`DARKBLOOM_INKLING2_OPROJ_PRE`, default ON; 0 = NR=3 strided).
    static let oProjPreEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_OPROJ_PRE"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// `INK2_OPROJ_PREPACK=0|1` (default `1`): store pregated BF16 attention output from `attendFusedPrep`
    /// directly in W3 pair layout so `oProjPostAttnConvPreKernel` uses one `uint4` load/lane/K32 and drops
    /// 4 SIMD shuffles (`0-ULP`, `0 B` extra wired RAM).
    static let oProjPrepackEnabled: Bool =
        ProcessInfo.processInfo.environment["INK2_OPROJ_PREPACK"] != "0"

    /// `DARKBLOOM_INKLING2_SLC_TOUCH_OPROJ_MB`: MB of `oProj` `packedPreTile` to pre-load into SLC
    /// concurrently with `attendFusedPrep` (default `5` when `oProjPreEnabled && slcTouchQkvMB > 0`, else `0`; 0-ULP).
    static let slcTouchOProjMB: Int = {
        if let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_SLC_TOUCH_OPROJ_MB"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
            let v = Int(raw)
        {
            return max(0, min(v, 16))
        }
        return (oProjPreEnabled && slcTouchQkvMB > 0) ? 5 : 0
    }()

    /// Master toggle for D7-6 decode optimizations (`DARKBLOOM_INKLING2_D7_6`, default ON; `"0"` reverts
    /// all 3 levers to exact `eddd0641` baseline for clean single-binary ABBA).
    static let d76Enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_D7_6"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// `DARKBLOOM_INKLING2_SLC_TOUCH_TGS`: threadgroups (256 threads each) for `slcTouchKernel`
    /// (default `16`).
    static let slcTouchTGs: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_SLC_TOUCH_TGS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return max(1, min(raw.flatMap(Int.init) ?? 16, 128))
    }()

    /// `DARKBLOOM_INKLING2_SLC_DSPARK_MB`: MB of DSpark O-proj + MLP weights to pre-load during
    /// `sdpaMerge` / `postAttentionNorm` (`STRIDE=8`, `TGS=16`; default `4` when `D7_6` ON, else `0`; 0-ULP).
    static let slcDsparkMB: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_SLC_DSPARK_MB"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw.flatMap(Int.init).map { max(0, min($0, 16)) } ?? (d76Enabled ? 4 : 0)
    }()

    /// `DARKBLOOM_INKLING2_SLC_MOE_EXP`: number of live-row support-ranked predicted experts to
    /// pre-load into SLC (`1024 KB`/expert, `STRIDE=8`, `TGS=8`; default `6` when `D7_6` ON, else `0`).
    static let slcMoeExp: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_SLC_MOE_EXP"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw.flatMap(Int.init).map { max(0, min($0, 32)) } ?? (d76Enabled ? 6 : 0)
    }()

    private struct BankEntry {
        let snapshots: [MLXArray]
        let bank: Inkling2BytesRows?
    }

    private static let lock = NSLock()
    // Retain descriptor snapshots because Module.update can replace a weight's context in place.
    nonisolated(unsafe) private static var codes: [UInt: (MLXArray, Inkling2BytesRows?)] = [:]
    nonisolated(unsafe) private static var banks: [[UInt]: BankEntry] = [:]

    private static func weightIdentity(_ weight: MLXArray) -> UInt? {
        var id: UInt = 0
        var canCache = false
        guard _mlx_array_constant_cache_identity(&id, &canCache, weight.ctx) == 0, canCache else { return nil }
        return id
    }

    private static func weightIdentities(_ weights: [MLXArray]) -> [UInt]? {
        var ids: [UInt] = []
        ids.reserveCapacity(weights.count)
        for weight in weights {
            guard let id = weightIdentity(weight) else { return nil }
            ids.append(id)
        }
        return ids
    }

    private struct LaunchKey: Hashable {
        let kind: Int
        let k: Int
        let rows: Int
        let total: Int
        let base: Int
        let sk: Int
        let sizesHash: Int
        let sourcesHash: Int
        let flags: Int
    }

    private final class LaunchCache: @unchecked Sendable {
        private let lock = NSLock()
        private var launches: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

        func launch(_ key: LaunchKey, _ make: () -> MLXFast.MLXFastKernel.Launch)
            -> MLXFast.MLXFastKernel.Launch
        {
            lock.withLock {
                if let cached = launches[key] { return cached }
                let created = make()
                launches[key] = created
                return created
            }
        }
    }

    private final class Constants: @unchecked Sendable {
        private let lock = NSLock()
        private var dummies: [DType: MLXArray] = [:]
        private var params: [[UInt32]: MLXArray] = [:]

        func dummy(_ dtype: DType) -> MLXArray {
            lock.withLock {
                if let cached = dummies[dtype] { return cached }
                let a = MLXArray.zeros([8], dtype: dtype)
                eval(a)
                dummies[dtype] = a
                return a
            }
        }

        func params(_ values: [Float]) -> MLXArray {
            let padded = values + Array(repeating: 0, count: max(0, 8 - values.count))
            let key = padded.map(\.bitPattern)
            return lock.withLock {
                if let cached = params[key] { return cached }
                let a = MLXArray(padded)
                eval(a)
                params[key] = a
                return a
            }
        }
    }

    private static let launches = LaunchCache()
    private static let constants = Constants()

    /// The coded product of `x` (`[R, K]`) with `w`, or nil (off, too many rows, unsupported).
    public static func product(_ x: MLXArray, _ w: MLXArray) -> MLXArray? {
        guard active, Inkling2Kernels.narrowOperands,
            x.ndim == 2, (1 ... maxRows).contains(x.dim(0)), x.dtype == .bfloat16,
            w.dtype == .bfloat16, w.ndim == 2, w.dim(0) >= 8, w.dim(1) % 32 == 0
        else { return nil }
        return coded(w)?.product(x)
    }

    /// 0-ULP bit-exact lossless `k4` 1-row GEMV for large BF16 unembedding (`lm_head`),
    /// matching MLX `gemv_bfloat16_bm8_bn1_sm1_sn32_tm4_tn4` (-25.6% DRAM latency).
    static func prefillGemv(_ x: MLXArray, _ w: MLXArray) -> MLXArray? {
        guard active, prefillUnembedEnabled, Inkling2Kernels.narrowOperands,
            x.dtype == .bfloat16, w.dtype == .bfloat16, w.ndim == 2
        else { return nil }
        let n = w.dim(0), k = w.dim(1)
        guard n >= 32768, k >= 128, k % 128 == 0, x.dim(-1) == k else { return nil }
        let rows = x.size / k
        guard rows == 1 else { return nil }
        guard let bank = coded(w, buildTile: false) else { return nil }
        let xFlat = x.ndim == 1 ? x : x.reshaped([k])
        let key = LaunchKey(
            kind: 6, k: k, rows: 1, total: n, base: bank.base, sk: 32,
            sizesHash: 0, sourcesHash: 0, flags: 0)
        let launch = launches.launch(key) {
            let tg = 256
            let tgs = (n + 15) / 16
            return Inkling2BytesRows.prefillGemvKernel.prepare(
                template: [("N", n), ("K", k), ("BASE", bank.base)],
                grid: (tgs * tg, 1, 1), threadGroup: (tg, 1, 1),
                outputShapes: [[n]], outputDTypes: [.bfloat16])
        }
        let y = launch([xFlat, bank.packed, bank.escapes, bank.rowOffsets])[0]
        return y.reshaped(Array(x.shape.dropLast()) + [n])
    }

    /// Code for `w`, built on first use; the weight is retained with it so its identity stays unique.
    public static func coded(_ w: MLXArray) -> Inkling2BytesRows? {
        coded(w, buildTile: true)
    }

    private static func coded(_ w: MLXArray, buildTile: Bool) -> Inkling2BytesRows? {
        lock.withLock {
            guard let id = weightIdentity(w) else { return nil }
            if let entry = codes[id] { return entry.1 }
            let snapshot = w.sharingArray()
            guard let snapshotID = weightIdentity(snapshot) else { return nil }
            if let entry = codes[snapshotID] { return entry.1 }
            let built = try? Inkling2BytesRows(snapshot, buildTile: buildTile)
            codes[snapshotID] = (snapshot, built)
            return built
        }
    }

    /// Concatenated coded bank for BF16 matrices sharing K, keyed by ordered weight descriptors.
    static func codedBank(_ weights: [MLXArray], preSizes: [Int]? = nil) -> Inkling2BytesRows? {
        bankEntry(weights, preSizes: preSizes)?.bank
    }

    private static func bankEntry(_ weights: [MLXArray], preSizes: [Int]?) -> BankEntry? {
        guard let ids = weightIdentities(weights) else { return nil }
        if let hit = lock.withLock({ banks[ids] }) { return hit }
        let snapshots = weights.map { $0.sharingArray() }
        guard let key = weightIdentities(snapshots) else { return nil }
        let combined = snapshots.count == 1 ? snapshots[0] : concatenated(snapshots, axis: 0)
        let built = try? Inkling2BytesRows(combined, buildTile: true, preSizes: preSizes)
        return lock.withLock {
            if let hit = banks[key] { return hit }
            let entry = BankEntry(snapshots: snapshots, bank: built)
            banks[key] = entry
            return entry
        }
    }

    /// Returns the cached `packedPreTile` for `weights` without encoding on miss.
    static func cachedPreTile(_ weights: [MLXArray]) -> MLXArray? {
        guard let key = weightIdentities(weights) else { return nil }
        return lock.withLock { banks[key]?.bank?.packedPreTile }
    }

    private static func dtypeCode(_ dtype: DType) -> Int {
        switch dtype {
        case .bfloat16: return 1
        case .float16: return 2
        case .float32: return 3
        case .uint32: return 4
        case .uint8: return 5
        case .int32: return 6
        case .uint16: return 7
        default: return 0
        }
    }

    /// Issues `slcTouchKernel` to stream the first `byteCount` bytes of static `buffer` into SLC
    /// concurrently with the partner kernel after `orderDep`.
    static func slcTouch(
        _ buffer: MLXArray, byteCount: Int, orderDep: MLXArray,
        tgsOverride: Int? = nil, strideOverride: Int = 1
    ) -> MLXArray? {
        guard byteCount > 0 else { return nil }
        let effStride = max(1, strideOverride)
        let nVec4 = min(buffer.nbytes / 16, byteCount / 16) / effStride
        guard nVec4 > 0 else { return nil }
        let tgs = max(1, min(tgsOverride ?? slcTouchTGs, 128))
        let key = LaunchKey(
            kind: 19, k: nVec4, rows: tgs, total: 0, base: 0, sk: 8,
            sizesHash: dtypeCode(buffer.dtype), sourcesHash: dtypeCode(orderDep.dtype),
            flags: effStride)
        let launch = launches.launch(key) {
            Inkling2BytesRows.slcTouchKernel.prepare(
                template: [("NVEC4", nVec4), ("STRIDE", effStride)],
                grid: (tgs * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[tgs * 8]], outputDTypes: [.uint32])
        }
        return launch([buffer, orderDep])[0]
    }

    /// Issues `slcTouchExpertsRankedKernel` (`1024 KB`/expert, `STRIDE=8`, `TGS=8`, live-row
    /// support-ranked top-`slcMoeExp` experts) concurrently with the MLP router/mix stage (0-ULP).
    static func slcTouchExpertsRanked(
        _ weights: MLXArray, experts: Int, predIds: MLXArray, predLiveRows: MLXArray,
        orderDep: MLXArray, firstOnly: Bool = false
    ) -> MLXArray? {
        let reqExp = firstOnly ? min(slcMoeExp, 1) : slcMoeExp
        let predLen = predIds.size
        guard reqExp > 0, experts > 0, predIds.dtype == .uint32, predLiveRows.dtype == .int32,
            predLen > 0, predLen <= 32, predLen % 8 == 0
        else { return nil }
        let nExp = min(reqExp, predLen)
        let bytesPerExpert = weights.nbytes / experts
        guard bytesPerExpert >= 16, weights.nbytes % (experts * 16) == 0 else { return nil }
        let expV4 = bytesPerExpert / 16
        let touchV4 = min(expV4, (1024 * 1024) / 16)
        let effStride = 8
        let stepsPerExp = touchV4 / effStride
        guard stepsPerExp > 0 else { return nil }
        let tgs = 8
        let key = LaunchKey(
            kind: 22, k: stepsPerExp, rows: tgs, total: expV4, base: nExp, sk: experts,
            sizesHash: dtypeCode(weights.dtype), sourcesHash: dtypeCode(orderDep.dtype),
            flags: effStride | (predLen << 5))
        let launch = launches.launch(key) {
            Inkling2BytesRows.slcTouchExpertsRankedKernel.prepare(
                template: [
                    ("N_EXP", nExp), ("NUM_EXPERTS", experts), ("EXP_V4", expV4),
                    ("STEPS_PER_EXP", stepsPerExp), ("STRIDE", effStride), ("PRED_LEN", predLen),
                ],
                grid: (tgs * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[tgs * 8]], outputDTypes: [.uint32])
        }
        return launch([weights, predIds, predLiveRows, orderDep])[0]
    }

    /// Pre-encodes all BF16 attention input/output projections (and router/gate banks) of `model`
    /// on the GPU during `LanguageModel.prepare()` with batched bit-exact verification.
    static func warm(_ model: Inkling2Model) {
        guard active, Inkling2Kernels.narrowOperands else { return }
        var candidates: [(weights: [MLXArray], preSizes: [Int]?)] = []
        candidates.reserveCapacity(model.model.layers.count * 4)
        for layer in model.model.layers {
            let attn = layer.attention
            let q = attn.queryProjection.weight
            let r = attn.relativeLinear.weight
            let s = attn.sinkProjection.weight
            let g = attn.outputGate.weight
            let k = attn.keyProjection.weight
            let v = attn.valueProjection.weight
            let o = attn.outputProjection.weight
            var attnInputs: [MLXArray] = [q, r, s, g, k]
            if layer.isFull,
                let kc = attn.keyConvolution as? Inkling2DynamicShortConvolution,
                let vc = attn.valueConvolution as? Inkling2DynamicShortConvolution
            {
                attnInputs.append(kc.weightProjection)
                attnInputs.append(v)
                attnInputs.append(vc.weightProjection)
            } else {
                attnInputs.append(v)
            }
            if attnInputs.allSatisfy({ $0.dtype == .bfloat16 && $0.ndim == 2 && $0.dim(1) % 32 == 0 })
            {
                let sizes = attnInputs.map { $0.dim(0) }
                let total = sizes.reduce(0, +)
                if total * attnInputs[0].dim(1) >= minimumSegmentedElements {
                    candidates.append((attnInputs, segPreEnabled && total >= 4096 ? sizes : nil))
                }
            }
            if o.dtype == .bfloat16 && o.ndim == 2 && o.dim(1) % 32 == 0
                && o.dim(0) * o.dim(1) >= minimumSegmentedElements
            {
                let oPre = (oProjPreEnabled && segPreEnabled && o.dim(0) >= 2048 && o.dim(0) % 16 == 0) ? [o.dim(0)] : nil
                candidates.append(([o], oPre))
            }
            let rw = Inkling2Kernels.halfCopiesForRouter(layer.mlp.router.weight)
            if rw.dtype == .bfloat16 && rw.ndim == 2 && rw.dim(1) % 32 == 0
                && rw.dim(0) * rw.dim(1) >= minimumSegmentedElements
            {
                candidates.append(([rw], nil))
            }
            if let controllers = layer.controllers {
                let downs = [controllers.query.down, controllers.key.down, controllers.value.down]
                if downs.allSatisfy({ $0.dtype == .bfloat16 && $0.ndim == 2 && $0.dim(1) % 32 == 0 })
                {
                    let total = downs.reduce(0) { $0 + $1.dim(0) }
                    if total * downs[0].dim(1) >= minimumSegmentedElements {
                        candidates.append((downs, nil))
                    }
                }
                let md = controllers.mlp.down
                if md.dtype == .bfloat16 && md.ndim == 2 && md.dim(1) % 32 == 0
                    && md.dim(0) * md.dim(1) >= minimumSegmentedElements
                {
                    candidates.append(([md], nil))
                }
            }
        }
        var idx = 0
        while idx < candidates.count {
            let end = min(idx + 12, candidates.count)
            do {
                var pending:
                    [(key: [UInt], weights: [MLXArray], combined: MLXArray, preSizes: [Int]?)] =
                        []
                pending.reserveCapacity(end - idx)
                for cand in candidates[idx ..< end] {
                    let snapshots = cand.weights.map { $0.sharingArray() }
                    guard let key = weightIdentities(snapshots),
                        lock.withLock({ banks[key] == nil })
                    else { continue }
                    let combined =
                        snapshots.count == 1 ? snapshots[0] : concatenated(snapshots, axis: 0)
                    pending.append((key, snapshots, combined, cand.preSizes))
                }
                if !pending.isEmpty {
                    let built = Inkling2BytesRows.encodeBatch(
                        pending.map(\.combined), preSizesList: pending.map(\.preSizes))
                    lock.withLock {
                        for (entry, bank) in zip(pending, built) where banks[entry.key] == nil {
                            banks[entry.key] = BankEntry(snapshots: entry.weights, bank: bank)
                        }
                    }
                }
            }
            Memory.clearCache()
            idx = end
        }
        if prefillUnembedEnabled {
            let lmW = model.lmHead.weight
            if lmW.dtype == .bfloat16, lmW.ndim == 2, lmW.dim(0) >= 32768, lmW.dim(1) % 128 == 0 {
                _ = coded(lmW, buildTile: false)
            }
        }
        Memory.clearCache()
    }

    private static func preparePreProduct(
        segments: [Inkling2Kernels.Segment], sizes: [Int], k: Int, sk: Int, rows: Int, total: Int,
        bank: Inkling2BytesRows, outType: DType, shuf: Bool, paired: Bool, flatPairs: Bool,
        touch: Bool, partition: Int = 0
    ) -> MLXFast.MLXFastKernel.Launch {
        var template: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("OT", outType), ("K", k), ("SK", sk),
            ("NSEG", segments.count), ("NTOT", total), ("BASE", bank.base),
            ("SHUF", shuf), ("PAIRED_X", paired), ("FLAT_PAIRS", flatPairs), ("PAIR_ROWS", paired ? rows : 3),
            ("CACHE_EXP", bank.hasExponentRecords), ("COMPACT", bank.hasCompactPlanes),
        ]
        for i in 0 ..< 8 {
            template.append(("N\(i)", i < sizes.count ? sizes[i] : 8))
            template.append(("X\(i)", i < segments.count ? segments[i].input : 0))
        }
        if partition != 0 {
            let gate = partition == 2, gateTiles = (sizes[3] + 15) / 16
            let count = gate ? gateTiles : bank.preTileCount - gateTiles
            let width = gate ? sizes[3] : total - sizes[3]
            let kernel = gate ? Inkling2BytesRows.qkvGate
                : (touch ? Inkling2BytesRows.qkvCoreDep : Inkling2BytesRows.qkvCore)
            return kernel.prepare(
                template: template, grid: (count * 32 * sk, 1, 1),
                threadGroup: (32 * sk, 1, 1), outputShapes: [[rows, width]], outputDTypes: [outType])
        }
        let kernel = touch ? Inkling2BytesRows.segmentedPreTouchKernel : Inkling2BytesRows.segmentedPreKernel
        return kernel.prepare(
            template: template, grid: (bank.preTileCount * 32 * sk, 1, 1),
            threadGroup: (32 * sk, 1, 1), outputShapes: [[rows, total]], outputDTypes: [outType])
    }

    final class PairedProjectionPlan: @unchecked Sendable {
        private struct Binding {
            let ids: [UInt]
            let entry: BankEntry
            let tile: MLXArray
            let bankInputs: [MLXArray]
            let launch, launchWithTouch: MLXFast.MLXFastKernel.Launch
            let branch: (core: MLXFast.MLXFastKernel.Launch, coreDep: MLXFast.MLXFastKernel.Launch,
                         gate: MLXFast.MLXFastKernel.Launch)?

            func matches(_ segments: [Inkling2Kernels.Segment]) -> Bool {
                for i in 0 ..< ids.count {
                    if weightIdentity(segments[i].weight) != ids[i] { return false }
                }
                return true
            }
        }

        private let spec: Inkling2Kernels.PreparedSegments
        private let planes: Int
        private let lock = NSLock()
        // A pair of BF16 vectors always holds four lanes, but the
        // projection result has exactly the requested number of rows.
        private var binding: Binding?
        private var binding4: Binding?

        init?(spec: Inkling2Kernels.PreparedSegments?, planes: Int) {
            guard flatProjectionPairs, projectionPairsEnabled, Inkling2Kernels.narrowOperands,
                let spec, spec.weightType == .bfloat16, spec.total >= 4096,
                spec.total * spec.k >= minimumSegmentedElements,
                spec.segments.allSatisfy({ (0 ..< planes).contains($0.input) }),
                Inkling2Kernels.operandType(x: .bfloat16, weight: .bfloat16, dense: true) == .bfloat16
            else { return nil }
            self.spec = spec
            self.planes = planes
        }

        func product(
            _ pairs: MLXArray, rows: Int, touch: (bytes: Int, orderDep: MLXArray)?,
            parallelGate: ((MLXArray) -> Void)? = nil
        ) -> MLXArray? {
            guard projectionPairsEnabled, pairs.dtype == .bfloat16, pairs.ndim == 3,
                pairs.dim(0) == planes, pairs.dim(1) == 4, pairs.dim(2) == spec.k
            else { return nil }
            let bound: Binding? = lock.withLock {
                if rows == 4 {
                    if let binding4, binding4.matches(spec.segments) { return binding4 }
                    binding4 = nil
                } else {
                    if let binding, binding.matches(spec.segments) { return binding }
                    binding = nil
                }
                for i in spec.segments.indices {
                    let weight = spec.segments[i].weight
                    guard weight.dtype == spec.weightType, weight.ndim == 2,
                        weight.dim(0) == spec.sizes[i], weight.dim(1) == spec.k
                    else { return nil }
                }
                guard let entry = bankEntry(spec.segments.map(\.weight), preSizes: spec.sizes),
                    let ids = weightIdentities(entry.snapshots), let bank = entry.bank,
                    bank.preTileSK == spec.sk, bank.preTileSizes == spec.sizes,
                    let tile = bank.packedPreTile, let mask = bank.preEscMask
                else { return nil }
                func prepare(touch: Bool, partition: Int = 0) -> MLXFast.MLXFastKernel.Launch {
                    preparePreProduct(
                        segments: spec.segments, sizes: spec.sizes, k: spec.k, sk: spec.sk,
                        rows: rows, total: spec.total, bank: bank, outType: .bfloat16,
                        shuf: true, paired: true, flatPairs: true, touch: touch, partition: partition)
                }
                let canSplit = rows == 3 && spec.k == 2304 && spec.sk == 8
                    && (spec.sizes.count == 6 || spec.sizes.count == 8)
                    && spec.sizes[3] == 3072 && spec.segments[3].input == 0
                    && spec.sizes.allSatisfy { $0 >= 8 && $0 % 8 == 0 }
                    && spec.sizes.reduce(0, +) == spec.total
                    && spec.sizes.reduce(0, { $0 + ($1 + 15) / 16 }) == bank.preTileCount
                let result = Binding(
                    ids: ids, entry: entry, tile: tile, bankInputs: [tile, bank.escapes, bank.rowOffsets, mask],
                    launch: prepare(touch: false), launchWithTouch: prepare(touch: true),
                    branch: canSplit ? (
                        core: prepare(touch: false, partition: 1),
                        coreDep: prepare(touch: true, partition: 1),
                        gate: prepare(touch: true, partition: 2)
                    ) : nil)
                if rows == 4 { binding4 = result } else { binding = result }
                return result
            }
            guard let bound else { return nil }
            var args = [pairs, pairs, pairs] + bound.bankInputs + [Inkling2Kernels.liveRowsScalar()]
            if let parallelGate, let branch = bound.branch {
                let main: MLXArray
                if let touch, let dep = slcTouch(bound.tile, byteCount: touch.bytes, orderDep: touch.orderDep) {
                    main = branch.coreDep(args + [dep])[0]
                } else {
                    main = branch.core(args)[0]
                }
                // This edge lets attention and the gate share a producer. The gate
                // only reads the packed input and weight bank and writes its own output.
                let gate = branch.gate(args + [main])[0]
                parallelGate(gate)
                return main
            }
            if let touch, let dep = slcTouch(bound.tile, byteCount: touch.bytes, orderDep: touch.orderDep) {
                args.append(dep)
                return bound.launchWithTouch(args)[0]
            }
            return bound.launch(args)[0]
        }
    }

    /// Coded replacement for `Inkling2Kernels.segmentedProduct` (1 ... 8 BF16 rows, BF16 weights).
    /// Returns nil when off or not covered so the caller falls back to the raw kernel.
    static func segmentedProduct(
        _ inputs: [MLXArray], _ segments: [Inkling2Kernels.Segment], outType: DType,
        projectionPairs: MLXArray? = nil, slcDep: MLXArray? = nil
    ) -> MLXArray? {
        guard active, Inkling2Kernels.narrowOperands,
            let x0 = inputs.first, x0.ndim == 2, x0.dtype == .bfloat16,
            !segments.isEmpty, segments.count <= 8, inputs.count <= 3
        else { return nil }
        let (rows, k) = (x0.dim(0), x0.dim(1))
        guard (1 ... maxRows).contains(rows), k % 32 == 0, k >= 32,
            inputs.allSatisfy({ $0.shape == x0.shape && $0.dtype == .bfloat16 }),
            segments.allSatisfy({
                $0.weight.ndim == 2 && $0.weight.dim(1) == k && $0.weight.dtype == .bfloat16
                    && $0.input < inputs.count && $0.weight.dim(0) > 0
            })
        else { return nil }
        let sizes = segments.map { $0.weight.dim(0) }
        let total = sizes.reduce(0, +)
        guard total * k >= minimumSegmentedElements else { return nil }
        let weights = segments.map(\.weight)
        let wantPreSizes = (segPreEnabled && tileEnabled && total >= 4096) ? sizes : nil
        guard let bank = codedBank(weights, preSizes: wantPreSizes) else { return nil }
        let sk = Inkling2Kernels.segmentedSplitK(k, outputs: total)
        let opt = Inkling2Kernels.operandType(x: .bfloat16, weight: .bfloat16, dense: true)
        guard opt == .bfloat16 else { return nil }
        let sizesHash = sizes.enumerated().reduce(0) { $0 &* 131 &+ $1.element &* 7 &+ $1.offset }
        let sourcesHash = segments.reduce(0) { $0 * 4 + $1.input }
        let xs = (0 ..< 3).map { $0 < inputs.count ? inputs[$0] : x0 }
        let bankArrays = [bank.packed, bank.escapes, bank.rowOffsets]

        let split =
            Inkling2Kernels.gemvSplitCovers(rows: rows, outputs: total, inputs: k, operand: opt)
            || (Inkling2Kernels.gemvSite("seg")
                && Inkling2Kernels.gemvCovers(rows: rows, outputs: total, inputs: k, operand: opt)
                && 32 % sk == 0)
        if rows == 1 && split && total < 4096 {
            let threads = rows * total * sk
            let tg =
                threads <= Inkling2Kernels.smallGemvThreads
                ? Inkling2Kernels.smallGemvThreadgroup : 256
            let key = LaunchKey(
                kind: 1, k: k, rows: rows, total: total, base: bank.base, sk: sk,
                sizesHash: sizesHash, sourcesHash: sourcesHash,
                flags: (outType == .float32 ? 1 : 0) + (tg << 2) + (segments.count << 12))
            let launch = launches.launch(key) {
                var template: [(String, any KernelTemplateArg)] = [
                    ("T", DType.bfloat16), ("OT", outType), ("K", k), ("SK", sk),
                    ("NSEG", segments.count), ("NTOT", total), ("BASE", bank.base),
                ]
                for i in 0 ..< 8 {
                    template.append(("N\(i)", i < sizes.count ? sizes[i] : 8))
                    template.append(("X\(i)", i < segments.count ? segments[i].input : 0))
                }
                return Inkling2BytesRows.segmentedGemvKernel.prepare(
                    template: template, grid: ((threads + tg - 1) / tg * tg, 1, 1),
                    threadGroup: (tg, 1, 1), outputShapes: [[rows, total]],
                    outputDTypes: [outType])
            }
            return launch(xs + bankArrays)[0]
        }

        let shuf = rows <= 4
        if segPreEnabled, tileEnabled, total >= 4096,
            bank.preTileSK == sk, bank.preTileSizes == sizes,
            let preTile = bank.packedPreTile, let escMask = bank.preEscMask
        {
            let paired = (rows == 3 || rows == 4) && projectionPairs?.shape == [inputs.count, 4, k]
                && projectionPairs?.dtype == .bfloat16
            let hasTouch = slcDep != nil
            let key = LaunchKey(
                kind: hasTouch ? 17 : 7, k: k, rows: rows, total: total, base: bank.base, sk: sk,
                sizesHash: sizesHash, sourcesHash: sourcesHash,
                flags: (outType == .float32 ? 1 : 0) + (shuf ? 16 : 0) + (paired ? 32 : 0)
                    + (bank.hasExponentRecords ? 64 : 0) + (bank.hasCompactPlanes ? 128 : 0)
                    + (segments.count << 12))
            let launch = launches.launch(key) {
                preparePreProduct(
                    segments: segments, sizes: sizes, k: k, sk: sk, rows: rows, total: total,
                    bank: bank, outType: outType, shuf: shuf, paired: paired, flatPairs: false, touch: hasTouch)
            }
            let operands: [MLXArray]
            if paired, let projectionPairs {
                let planes = inputs.indices.map { Inkling2Kernels.plane(projectionPairs, $0) }
                operands = (0 ..< 3).map { $0 < planes.count ? planes[$0] : planes[0] }
            } else {
                operands = xs
            }
            var args = operands + [preTile, bank.escapes, bank.rowOffsets, escMask, Inkling2Kernels.liveRowsScalar()]
            if let slcDep { args.append(slcDep) }
            return launch(args)[0]
        }

        let nr = total >= 4096 ? 2 : 1
        let useTile =
            tileEnabled && nr == 2 && bank.packedTile != nil
            && sizes.allSatisfy({ $0 >= 8 && $0 % 8 == 0 })
        let tiles = sizes.map { ($0 + 8 * nr - 1) / (8 * nr) }.reduce(0, +)
        let key = LaunchKey(
            kind: 2, k: k, rows: rows, total: total, base: bank.base, sk: sk,
            sizesHash: sizesHash, sourcesHash: sourcesHash,
            flags: (outType == .float32 ? 1 : 0) + (nr << 1) + (shuf ? 16 : 0)
                + (useTile ? 32 : 0) + (segments.count << 12))
        let launch = launches.launch(key) {
            var template: [(String, any KernelTemplateArg)] = [
                ("T", DType.bfloat16), ("OT", outType), ("K", k), ("SK", sk),
                ("NSEG", segments.count), ("NTOT", total), ("BASE", bank.base),
                ("NR", nr), ("SHUF", shuf), ("TILE", useTile),
            ]
            for i in 0 ..< 8 {
                template.append(("N\(i)", i < sizes.count ? sizes[i] : 8))
                template.append(("X\(i)", i < segments.count ? segments[i].input : 0))
            }
            return Inkling2BytesRows.segmentedKernel.prepare(
                template: template, grid: (tiles * 32 * sk, 1, 1),
                threadGroup: (32 * sk, 1, 1), outputShapes: [[rows, total]],
                outputDTypes: [outType])
        }
        let segBankArrays = [useTile ? bank.packedTile! : bank.packed, bank.escapes, bank.rowOffsets]
        return launch(xs + segBankArrays + [Inkling2Kernels.liveRowsScalar()])[0]
    }

    /// Fused `outputGate` + coded BF16 `oProj` for `1 ... 8` BF16 rows, eliminating the
    /// standalone `outputGate` launch and hiding weight DRAM latency behind the sigmoid SFU ops.
    static func outputGateProduct(
        attended: MLXArray, products: MLXArray, offset: Int, weight: MLXArray, outType: DType
    ) -> MLXArray? {
        guard active, Inkling2Kernels.narrowOperands,
            attended.ndim == 2, products.ndim == 2,
            attended.dtype == .bfloat16, products.dtype == .bfloat16,
            weight.ndim == 2, weight.dtype == .bfloat16
        else { return nil }
        let (rows, k) = (attended.dim(0), attended.dim(1))
        let n = weight.dim(0)
        let pntot = products.dim(1)
        guard (1 ... maxRows).contains(rows), products.dim(0) == rows,
            weight.dim(1) == k, k % 32 == 0, k >= 32, n >= 8,
            offset >= 0, offset % 8 == 0, pntot % 8 == 0, offset + k <= pntot,
            n * k >= minimumSegmentedElements
        else { return nil }
        let opt = Inkling2Kernels.operandType(x: .bfloat16, weight: .bfloat16, dense: true)
        guard opt == .bfloat16, let bank = codedBank([weight]) else { return nil }
        let sk = Inkling2Kernels.segmentedSplitK(k, outputs: n)
        let shuf = rows <= 4
        let tiles = (n + 15) / 16
        let key = LaunchKey(
            kind: 4, k: k, rows: rows, total: n, base: bank.base, sk: sk,
            sizesHash: pntot, sourcesHash: offset,
            flags: (outType == .float32 ? 1 : 0) + (shuf ? 2 : 0))
        let launch = launches.launch(key) {
            Inkling2BytesRows.outputGateSegmentedKernel.prepare(
                template: [
                    ("OT", outType), ("N", n), ("K", k), ("SK", sk),
                    ("BASE", bank.base), ("PNTOT", pntot), ("GO", offset), ("SHUF", shuf),
                ],
                grid: (tiles * 32 * sk, 1, 1), threadGroup: (32 * sk, 1, 1),
                outputShapes: [[rows, n]], outputDTypes: [outType])
        }
        return launch([
            attended, products, bank.packed, bank.escapes, bank.rowOffsets,
            Inkling2Kernels.liveRowsScalar(),
        ])[0]
    }

    /// `DARKBLOOM_INKLING2_ATTN_PREGATE=0` keeps the output-gate sigmoid in the oProj kernel
    /// instead of applying it once in the fused-prep attention epilogue (bit-identical either way).
    static let attnPregateEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ATTN_PREGATE"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// The coded bank `oProjPostAttnConv` launches with for a BF16 `[rows, k]` attention output,
    /// or nil when it would decline (shared by the call and the attention pregate predicate).
    static func oProjPostAttnConvBank(
        rows: Int, k: Int, products: MLXArray, offset: Int, weight: MLXArray,
        convState: MLXArray, convWeight: MLXArray, hidden: MLXArray, tokens: Int
    ) -> Inkling2BytesRows? {
        guard oProjPostAttnActive, active, Inkling2Kernels.narrowOperands,
            products.ndim == 2, products.dtype == .bfloat16,
            weight.ndim == 2, weight.dtype == .bfloat16,
            convState.ndim == 3, convState.dtype == .bfloat16, convState.dim(1) == 3,
            convWeight.dtype == .float32,
            hidden.ndim == 2, hidden.dtype == .bfloat16
        else { return nil }
        let n = weight.dim(0)
        let pntot = products.dim(1)
        guard (1 ... maxRows).contains(rows), products.dim(0) == rows,
            tokens >= 1, rows % tokens == 0,
            convState.dim(0) == rows / tokens, convState.dim(2) == n,
            convWeight.size == n * 4,
            hidden.dim(0) == rows, hidden.dim(1) == n,
            weight.dim(1) == k, k % 32 == 0, k >= 32, n >= 8, n % 8 == 0,
            offset >= 0, offset % 8 == 0, pntot % 8 == 0, offset + k <= pntot,
            n * k >= minimumSegmentedElements
        else { return nil }
        let opt = Inkling2Kernels.operandType(x: .bfloat16, weight: .bfloat16, dense: true)
        guard opt == .bfloat16 else { return nil }
        let oPre = (oProjPreEnabled && segPreEnabled && tileEnabled && n >= 2048 && n % 16 == 0) ? [n] : nil
        return codedBank([weight], preSizes: oPre)
    }

    /// True when `oProjPostAttnConv` with `forceNR == nil` is guaranteed to run `oProjPostAttnConvPreKernel`.
    static func oProjPostAttnWillUsePre(bank: Inkling2BytesRows, k: Int, n: Int) -> Bool {
        let sk = Inkling2Kernels.segmentedSplitK(k, outputs: n)
        return oProjPreEnabled && segPreEnabled && tileEnabled && n >= 2048 && n % 16 == 0
            && bank.packedPreTile != nil && bank.preEscMask != nil
            && bank.preTileSK == sk && bank.preTileSizes == [n]
    }

    /// Fused `outputGate` + coded BF16 `oProj` + 0-ULP `postAttnConv` (`KS = 4`) + residual add
    /// + conv-state capture for `1 ... 8` rows (`NR = 1, 2 PF=2, 3`, `liveRows`-aware).
    /// Returns `(residual, convState)` or `nil` when disabled or unsupported. `pregated`: `attended` already
    /// holds the gated BF16 values (attention epilogue), so the kernel skips the `prod` gate.
    /// `prepacked`: `attended` is in W3 pair layout `[4, k]` from `attendFusedPrep` (`PPACK`).
    static func oProjPostAttnConv(
        attended: MLXArray,
        products: MLXArray,
        offset: Int,
        weight: MLXArray,
        convState: MLXArray,
        convWeight: MLXArray,
        hidden: MLXArray,
        tokens: Int,
        tokensParams: MLXArray,
        boundary: Bool,
        capture: Bool,
        referenceRounding: Bool,
        allowLiveRowsSkip: Bool = true,
        forceNR: Int? = nil,
        pregated: Bool = false,
        prepacked: Bool = false,
        preResolvedBank: Inkling2BytesRows? = nil,
        slcDep: MLXArray? = nil
    ) -> (residual: MLXArray, convState: MLXArray)? {
        guard attended.ndim == 2, attended.dtype == .bfloat16, products.ndim == 2 else { return nil }
        let rows = products.dim(0)
        let k = attended.dim(1)
        guard attended.dim(0) == (prepacked ? 4 : rows),
            let bank = preResolvedBank ?? oProjPostAttnConvBank(
                rows: rows, k: k, products: products, offset: offset,
                weight: weight, convState: convState, convWeight: convWeight, hidden: hidden,
                tokens: tokens)
        else { return nil }
        let n = weight.dim(0)
        let pntot = products.dim(1)
        let sk = Inkling2Kernels.segmentedSplitK(k, outputs: n)
        if forceNR == nil, oProjPreEnabled, segPreEnabled, tileEnabled, n >= 2048, n % 16 == 0,
            let preTile = bank.packedPreTile, let escMask = bank.preEscMask,
            bank.preTileSK == sk, bank.preTileSizes == [n]
        {
            let shuf = rows <= 4
            let tiles = n / 16
            let lc = tokens == 1 ? 1 : 0
            let parRows = oProjParallelRows && 16 * rows <= 32 * sk
            let hasTouch = slcDep != nil
            let flags =
                2
                | (shuf ? 4 : 0)
                | (lc == 1 ? 16 : 0)
                | (referenceRounding ? 32 : 0)
                | (boundary ? 64 : 0)
                | (capture ? 128 : 0)
                | (tokens << 8)
                | (pregated ? 1 << 20 : 0)
                | (parRows ? 1 << 23 : 0)
                | (prepacked ? 1 << 24 : 0)
                | (oProjEpilogueHoist ? 1 << 25 : 0)
                | (bank.hasExponentRecords ? 1 << 26 : 0)
                | (bank.hasCompactPlanes ? 1 << 27 : 0)
            let key = LaunchKey(
                kind: hasTouch ? 18 : 11, k: k, rows: rows, total: n, base: bank.base, sk: sk,
                sizesHash: pntot, sourcesHash: offset, flags: flags)
            let outStateRows = capture ? rows : rows / tokens
            let launch = launches.launch(key) {
                let kernel = hasTouch
                    ? Inkling2BytesRows.oProjPostAttnConvPreTouchKernel
                    : Inkling2BytesRows.oProjPostAttnConvPreKernel
                return kernel.prepare(
                    template: [
                        ("N", n), ("K", k), ("SK", sk), ("BASE", bank.base),
                        ("PNTOT", pntot), ("GO", offset), ("SHUF", shuf),
                        ("LC", lc), ("RR", referenceRounding), ("PAREPI", parRows),
                        ("BOUNDARY", boundary), ("CAP", capture), ("PREGATED", pregated),
                        ("PREPACKED", prepacked), ("OHOIST", oProjEpilogueHoist),
                        ("CACHE_EXP", bank.hasExponentRecords), ("COMPACT", bank.hasCompactPlanes),
                    ],
                    grid: (tiles * 32 * sk, 1, 1), threadGroup: (32 * sk, 1, 1),
                    outputShapes: [[rows, n], [outStateRows, 3, n]],
                    outputDTypes: [.float32, .bfloat16])
            }
            var args: [MLXArray] = [
                attended, products, preTile, bank.escapes, bank.rowOffsets, escMask,
                convState, convWeight, hidden, tokensParams,
                Inkling2Kernels.liveRowsScalar(allowSkip: allowLiveRowsSkip),
            ]
            if let slcDep { args.append(slcDep) }
            let res = launch(args)
            return (res[0], res[1])
        }
        if prepacked { return nil }
        let reqNR = forceNR ?? oProjPostAttnNR
        let nr = reqNR == 3 && n % 24 == 0 ? 3 : (reqNR >= 2 && n % 16 == 0 ? 2 : 1)
        let shuf = rows <= 4
        let tiles = n / (8 * nr)
        let lc = tokens == 1 ? 1 : 0
        let parRows = oProjParallelRows && 8 * nr * rows <= 32 * sk
        let flags =
            nr
            | (shuf ? 4 : 0)
            | (lc == 1 ? 16 : 0)
            | (referenceRounding ? 32 : 0)
            | (boundary ? 64 : 0)
            | (capture ? 128 : 0)
            | (tokens << 8)
            | (pregated ? 1 << 20 : 0)
            | (parRows ? 1 << 23 : 0)
        let key = LaunchKey(
            kind: 5, k: k, rows: rows, total: n, base: bank.base, sk: sk,
            sizesHash: pntot, sourcesHash: offset, flags: flags)
        let outStateRows = capture ? rows : rows / tokens
        let launch = launches.launch(key) {
            Inkling2BytesRows.oProjPostAttnConvKernel.prepare(
                template: [
                    ("N", n), ("K", k), ("SK", sk), ("BASE", bank.base),
                    ("PNTOT", pntot), ("GO", offset), ("NR", nr), ("SHUF", shuf),
                    ("LC", lc), ("RR", referenceRounding), ("PAREPI", parRows),
                    ("BOUNDARY", boundary), ("CAP", capture), ("PREGATED", pregated),
                ],
                grid: (tiles * 32 * sk, 1, 1), threadGroup: (32 * sk, 1, 1),
                outputShapes: [[rows, n], [outStateRows, 3, n]],
                outputDTypes: [.float32, .bfloat16])
        }
        let res = launch([
            attended, products, bank.packed, bank.escapes, bank.rowOffsets,
            convState, convWeight, hidden, tokensParams,
            Inkling2Kernels.liveRowsScalar(allowSkip: allowLiveRowsSkip),
        ])
        return (res[0], res[1])
    }

    /// Coded replacement for `Inkling2Kernels.transformedProduct` (one-row BF16 gate tails /
    /// output gate with BF16 weights). Returns nil when off or not covered.
    static func transformedProduct(
        _ input: Inkling2Kernels.TransformedInput, _ segments: [Inkling2Kernels.Segment],
        k: Int, dtype: DType, outType: DType
    ) -> MLXArray? {
        guard active, Inkling2Kernels.narrowOperands, dtype == .bfloat16,
            !segments.isEmpty, segments.count <= 8,
            segments.allSatisfy({
                $0.weight.ndim == 2 && $0.weight.dim(1) == k && $0.weight.dtype == .bfloat16
                    && $0.weight.dim(0) > 0
            })
        else { return nil }
        let sizes = segments.map { $0.weight.dim(0) }
        let total = sizes.reduce(0, +)
        guard total * k >= minimumSegmentedElements else { return nil }
        let sk = Inkling2Kernels.segmentedSplitK(k, outputs: total)
        let opt = Inkling2Kernels.operandType(x: .bfloat16, weight: .bfloat16, dense: true)
        guard Inkling2Kernels.gemvSite("seg"), opt == .bfloat16, k % 32 == 0, 32 % sk == 0
        else { return nil }

        let mode: Int
        let normType: DType
        let go: Int
        let arrays: [MLXArray]
        let eps: Float
        let dummyF = constants.dummy(.float32)
        let dummyT = constants.dummy(.bfloat16)
        switch input {
        case .gateTails(let vals, let parts, let norms, let e):
            guard vals.dim(1) == 1, vals.dim(2) == k, parts.dim(1) == 1 else { return nil }
            mode = 1
            normType = norms[0].dtype
            go = 0
            eps = e
            arrays =
                [vals, parts] + (0 ..< 3).map { norms[min($0, norms.count - 1)] }
                + [dummyT, dummyT]
        case .outputGate(let attended, let products, let offset):
            if segments.count == 1,
                let fused = outputGateProduct(
                    attended: attended, products: products, offset: offset,
                    weight: segments[0].weight, outType: outType)
            {
                return fused
            }
            guard attended.dim(0) == 1, attended.dim(1) == k, products.dim(0) == 1,
                offset % 8 == 0, offset + k <= products.dim(1)
            else { return nil }
            mode = 2
            normType = .bfloat16
            go = offset
            eps = 0
            arrays = [dummyF, dummyF, dummyT, dummyT, dummyT, attended, products]
        }

        let weights = segments.map(\.weight)
        guard let bank = codedBank(weights) else { return nil }
        let tg =
            total * sk <= Inkling2Kernels.smallGemvThreads
            ? Inkling2Kernels.smallTransformedThreadgroup
            : total * sk < 256 * Inkling2Kernels.transformedMinimumGroups
                ? Inkling2Kernels.transformedThreadgroup : 256
        let sizesHash = sizes.enumerated().reduce(0) { $0 &* 131 &+ $1.element &* 7 &+ $1.offset }
        let sourcesHash = segments.reduce(0) { $0 * 4 + $1.input } &* 31 &+ go
        let flags =
            (outType == .float32 ? 1 : 0) + (normType == .float32 ? 2 : 0)
            + (mode << 2) + (tg << 4) + (segments.count << 14)
        let key = LaunchKey(
            kind: 3, k: k, rows: 1, total: total, base: bank.base, sk: sk,
            sizesHash: sizesHash, sourcesHash: sourcesHash, flags: flags)
        let launch = launches.launch(key) {
            var template: [(String, any KernelTemplateArg)] = [
                ("T", DType.bfloat16), ("OT", outType), ("NWT", normType), ("K", k),
                ("SK", sk), ("NSEG", segments.count), ("NTOT", total), ("BASE", bank.base),
                ("XMODE", mode), ("GO", go), ("TG", tg),
                ("XPAD", Inkling2Kernels.stagedInputPadding),
                ("STAGE", Inkling2Kernels.stagedInputs),
            ]
            for i in 0 ..< 8 {
                template.append(("N\(i)", i < sizes.count ? sizes[i] : 8))
                template.append(("X\(i)", i < segments.count ? segments[i].input : 0))
            }
            return Inkling2BytesRows.transformedGemvKernel.prepare(
                template: template, grid: ((total * sk + tg - 1) / tg * tg, 1, 1),
                threadGroup: (tg, 1, 1), outputShapes: [[1, total]], outputDTypes: [outType])
        }
        return launch(
            arrays + [bank.packed, bank.escapes, bank.rowOffsets, constants.params([eps])])[0]
    }
}
