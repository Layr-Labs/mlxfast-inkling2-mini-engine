// Lossless 4-bit-exponent BF16 weights inside rowProduct and fused segmented/transformed decode/verify kernels (1 to 8 rows).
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
    let escapes: MLXArray
    let rowOffsets: MLXArray

    public var byteCount: Int {
        packed.nbytes + escapes.nbytes + rowOffsets.nbytes
    }

    private init(
        rows: Int, columns: Int, base: Int,
        packed: MLXArray, escapes: MLXArray, rowOffsets: MLXArray
    ) {
        self.rows = rows
        self.columns = columns
        self.base = base
        self.packed = packed
        self.escapes = escapes
        self.rowOffsets = rowOffsets
    }

    public convenience init(_ weight: MLXArray) throws {
        guard weight.ndim == 2, weight.dtype == .bfloat16, weight.dim(1) % 32 == 0 else {
            throw Inkling2Bytes.Failure.unsupported("coded rows need bf16 [N, K], K % 32 == 0")
        }
        guard let built = Self.encodeBatch([weight])[0] else {
            throw Inkling2Bytes.Failure.notExact("coded rows [\(weight.dim(0)), \(weight.dim(1))]")
        }
        self.init(
            rows: built.rows, columns: built.columns, base: built.base,
            packed: built.packed, escapes: built.escapes, rowOffsets: built.rowOffsets)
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
    fileprivate static func encodeBatch(_ weights: [MLXArray]) -> [Inkling2BytesRows?] {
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
                let escapes: MLXArray
                let rowOffsets: MLXArray
                let ok: MLXArray
            }
            var finalItems: [FinalItem] = []
            finalItems.reserveCapacity(packedItems.count)
            var toEval: [MLXArray] = []
            toEval.reserveCapacity(packedItems.count * 4)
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
                finalItems.append(
                    FinalItem(packedItem: p, escapes: escapes, rowOffsets: rowOffsets, ok: ok))
                toEval.append(p.packed)
                toEval.append(escapes)
                toEval.append(rowOffsets)
                toEval.append(ok)
            }

            // Pass 3: evaluate escapes, bit-exact verification booleans, and materialize storage.
            eval(toEval)
            for f in finalItems {
                if f.ok.item(Bool.self) {
                    results[f.packedItem.item.index] = Inkling2BytesRows(
                        rows: f.packedItem.item.n, columns: f.packedItem.item.k,
                        base: f.packedItem.base, packed: f.packedItem.packed,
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

    static let codecHelpers = """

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
                    const uint4 wp0 = bytes_k4_decode8_u4(s0, c0, esc, offs, row0, k0, baseVal);
                    const uint4 wp1 = bytes_k4_decode8_u4(s1, c1, esc, offs, row1, k0, baseVal);
                    bytes_mma_1pair(acc0, wp0.x, ub.x, vb.x); bytes_mma_1pair(acc1, wp1.x, ub.x, vb.x);
                    bytes_mma_1pair(acc0, wp0.y, ub.y, vb.y); bytes_mma_1pair(acc1, wp1.y, ub.y, vb.y);
                    bytes_mma_1pair(acc0, wp0.z, ub.z, vb.z); bytes_mma_1pair(acc1, wp1.z, ub.z, vb.z);
                    bytes_mma_1pair(acc0, wp0.w, ub.w, vb.w); bytes_mma_1pair(acc1, wp1.w, ub.w, vb.w);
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
        inputNames: ["x0", "x1", "x2", "packed", "esc", "offs"],
        outputNames: ["out"],
        source: """
constexpr int NSB = K / 32;
const uint lane = thread_index_in_simdgroup;
const int ks = int(simdgroup_index_in_threadgroup), count = x0_shape[0];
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
if constexpr (NR == 3) {
    const int first1 = first0 + 8, first2 = first0 + 16;
    const int nb1 = first1 < nseg ? (nseg >= 8 ? min(first1, nseg - 8) : 0) : nb0;
    const int nb2 = first2 < nseg ? (nseg >= 8 ? min(first2, nseg - 8) : 0) : nb0;
    const int srcId = sources[seg];
    const device T* xsel = srcId == 0 ? x0 : srcId == 1 ? x1 : x2;
    const uint d1 = uint(nb1 - nb0), d2 = uint(nb2 - nb0);
    const uint sbd1 = d1 * uint(NSB * 12), sbd2 = d2 * uint(NSB * 12);
    const uint sbBase = wrow0 * uint(NSB * 12) + uint(sub * 2), cOff = 8u - uint(sub);
    const uint xo0 = uint(min(fn, count - 1) * K), xo1 = uint(min(fn + 1, count - 1) * K);
    const bool sameX = (xo1 == xo0);
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma clang loop unroll(disable)
    for (int s = ks; s < NSB; s += SK) {
        const uint sb0 = sbBase + uint(s) * 12u;
        uint2 s0 = *((const device uint2*)(packed + sb0)); uint c0 = packed[sb0 + cOff];
        uint2 s1 = *((const device uint2*)(packed + sb0 + sbd1)); uint c1 = packed[sb0 + sbd1 + cOff];
        const int kx = s * 32 + xoff;
        const bfloat4 ub = as_type<bfloat4>(ushort4((*((const device uint4*)(xsel + xo0 + kx))) >> sh));
        const bfloat4 vb = sameX ? ub : as_type<bfloat4>(ushort4((*((const device uint4*)(xsel + xo1 + kx))) >> sh));
        const int k0 = s * 32 + sub * 8;
        bytes_decode_mma_4x_bf16(acc0, s0, c0, esc, offs, wrow0, k0, uint(BASE), ub, vb);
        s0 = *((const device uint2*)(packed + sb0 + sbd2)); c0 = packed[sb0 + sbd2 + cOff];
        bytes_decode_mma_4x_bf16(acc1, s1, c1, esc, offs, wrow0 + d1, k0, uint(BASE), ub, vb);
        bytes_decode_mma_4x_bf16(acc2, s0, c0, esc, offs, wrow0 + d2, k0, uint(BASE), ub, vb);
    }
    threadgroup float* mine = buf + ks * 192;
    simdgroup_store(acc0, mine, 8); simdgroup_store(acc1, mine + 64, 8); simdgroup_store(acc2, mine + 128, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(thread_index_in_threadgroup); e < 192; e += int(threads_per_threadgroup.x)) {
        const int h = e >> 6, le = e & 63, nl = le % 8, c = le / 8;
        const int first = first0 + h * 8;
        if (c >= count || nl >= valid || first >= nseg) continue;
        const int nb = nseg >= 8 ? min(first, nseg - 8) : 0, n = nb + nl;
        if (n < first || n >= nseg) continue;
        const int at = h * 64 + nl * 8 + c;
        float v = buf[at]; for (int s = 1; s < SK; s++) v += buf[s * 192 + at];
        out[size_t(c) * NTOT + col + n] = static_cast<OT>(v);
    }
} else if constexpr (NR == 2) {
    const int first1 = first0 + 8;
    const int nb1 = first1 < nseg ? (nseg >= 8 ? min(first1, nseg - 8) : 0) : nb0;
    const int srcId = sources[seg];
    const device T* xsel = srcId == 0 ? x0 : srcId == 1 ? x1 : x2;
    const uint rowDelta = uint(nb1 - nb0);
    const uint sbDelta = rowDelta * uint(NSB * 12);
    const uint sbBase = wrow0 * uint(NSB * 12) + uint(sub * 2);
    const uint cOff = 8u - uint(sub);
    const uint xBase = uint(min(sub, count - 1)) * uint(K) + uint(xoff);
    const uint baseLane = lane & ~9u;
    const uint src01 = uint(bytes_shuf_lane(baseLane, min(fn, count - 1)))
        | (uint(bytes_shuf_lane(baseLane, min(fn + 1, count - 1))) << 16);
    const uint xo0 = uint(min(fn, count - 1) * K), xo1 = uint(min(fn + 1, count - 1) * K);
    const bool sameX = (xo1 == xo0);
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma clang loop unroll(disable)
    for (int s = ks; s < NSB; s += SK) {
        const uint sb0 = sbBase + uint(s) * 12u;
        const uint2 s0 = *((const device uint2*)(packed + sb0));
        const uint c0 = packed[sb0 + cOff];
        const uint2 s1 = *((const device uint2*)(packed + sb0 + sbDelta));
        const uint c1 = packed[sb0 + sbDelta + cOff];
        bfloat4 ub, vb;
        if constexpr (SHUF) {
            const uint4 xw = *((const device uint4*)(xsel + xBase + uint(s) * 32u));
            const uint2 mr = as_type<uint2>(ushort4(xw >> sh));
            const ushort s0L = ushort(src01), s1L = ushort(src01 >> 16);
            ub = as_type<bfloat4>(uint2(simd_shuffle(mr.x, s0L), simd_shuffle(mr.y, s0L)));
            vb = as_type<bfloat4>(uint2(simd_shuffle(mr.x, s1L), simd_shuffle(mr.y, s1L)));
        } else {
            const int kx = s * 32 + xoff;
            ub = as_type<bfloat4>(ushort4((*((const device uint4*)(xsel + xo0 + kx))) >> sh));
            vb = sameX ? ub : as_type<bfloat4>(ushort4((*((const device uint4*)(xsel + xo1 + kx))) >> sh));
        }
        bytes_decode_mma_2x4_bf16(acc0, acc1, s0, c0, s1, c1, esc, offs, wrow0, wrow0 + rowDelta, s * 32 + sub * 8, uint(BASE), ub, vb);
    }
    threadgroup float* mine0 = buf + ks * 128;
    simdgroup_store(acc0, mine0, 8); simdgroup_store(acc1, mine0 + 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int countE = x0_shape[0];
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
    const uint xBase = uint(min(sub, count - 1)) * uint(K) + uint(xoff);
    const uint baseLane = lane & ~9u;
    const uint src01 = uint(bytes_shuf_lane(baseLane, min(fn, count - 1)))
        | (uint(bytes_shuf_lane(baseLane, min(fn + 1, count - 1))) << 16);
    const uint xo0 = uint(min(fn, count - 1) * K), xo1 = uint(min(fn + 1, count - 1) * K);
    const bool sameX = (xo1 == xo0);
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma clang loop unroll(disable)
    for (int s = ks; s < NSB; s += SK) {
        const uint sb0 = sbBase + uint(s) * 12u;
        const uint2 s0 = *((const device uint2*)(packed + sb0));
        const uint c0 = packed[sb0 + cOff];
        bfloat4 ub, vb;
        if constexpr (SHUF) {
            const uint4 xw = *((const device uint4*)(xsel + xBase + uint(s) * 32u));
            const uint2 mr = as_type<uint2>(ushort4(xw >> sh));
            const ushort s0L = ushort(src01), s1L = ushort(src01 >> 16);
            ub = as_type<bfloat4>(uint2(simd_shuffle(mr.x, s0L), simd_shuffle(mr.y, s0L)));
            vb = as_type<bfloat4>(uint2(simd_shuffle(mr.x, s1L), simd_shuffle(mr.y, s1L)));
        } else {
            const int kx = s * 32 + xoff;
            ub = as_type<bfloat4>(ushort4((*((const device uint4*)(xsel + xo0 + kx))) >> sh));
            vb = sameX ? ub : as_type<bfloat4>(ushort4((*((const device uint4*)(xsel + xo1 + kx))) >> sh));
        }
        bytes_decode_mma_4x_bf16(acc, s0, c0, esc, offs, wrow0, s * 32 + sub * 8, uint(BASE), ub, vb);
    }
    simdgroup_store(acc, buf + ks * 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(thread_index_in_threadgroup); e < 64; e += int(threads_per_threadgroup.x)) {
        const int nl = e % 8, c = e / 8, n = nb0 + nl;
        if (c >= count || nl >= valid || n < first0 || n >= nseg) continue;
        const int at = nl * 8 + c;
        float v = buf[at]; for (int s = 1; s < SK; s++) v += buf[s * 64 + at];
        out[size_t(c) * NTOT + col + n] = static_cast<OT>(v);
    }
}
""",
        header: header)

    /// Fused `outputGate` + coded BF16 `oProj` for `1 ... 4` rows (`NR = 1` `#213` 43 GPR,
    /// `NR = 2` paired 2x4 MMA, or `NR = 3` streaming 52 GPR; 0 B spill on g17s, 4-lane `simd_shuffle`).
    fileprivate static let outputGateSegmentedKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_output_gate_product",
        inputNames: ["att", "prod", "packed", "esc", "offs"],
        outputNames: ["out"],
        source: """
constexpr int NSB = K / 32;
const uint lane = thread_index_in_simdgroup;
const int ks = int(simdgroup_index_in_threadgroup), count = att_shape[0];
const int qid = int(lane) / 4, fm = (qid & 4) + ((int(lane) / 2) % 4), fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
const uint sh = (fm & 1) ? 16u : 0u;
const int sub = fn / 2;
const uint myR = uint(min(sub, count - 1)), baseLane = lane & ~9u;
const uint aBase = myR * uint(K) + uint((fm / 2) * 8);
const uint pBase = myR * uint(PNTOT) + uint(GO + (fm / 2) * 8);
const uint src01 = uint(bytes_shuf_lane(baseLane, min(fn, count - 1)))
    | (uint(bytes_shuf_lane(baseLane, min(fn + 1, count - 1))) << 16);
const uint cOff = 8u - uint(sub);
if constexpr (NR == 1) {
    constexpr bool EVEN8 = (N % 8 == 0);
    const int first0 = int(threadgroup_position_in_grid.x) * 8;
    const int nb0 = EVEN8 ? first0 : min(first0, N - 8);
    const uint wrow0 = uint(nb0 + fm);
    const uint sbBase = wrow0 * uint(NSB * 12) + uint(sub * 2);
    threadgroup float buf[SK * 64];
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma clang loop unroll(disable)
    for (int s = ks; s < NSB; s += SK) {
        const uint sb0 = sbBase + uint(s) * 12u;
        const uint2 s0 = *((const device uint2*)(packed + sb0));
        const uint c0 = packed[sb0 + cOff];
        const uint kOff = uint(s) * 32u;
        const bfloat4 ab = as_type<bfloat4>(ushort4((*((const device uint4*)(att + aBase + kOff))) >> sh));
        const bfloat4 gb = as_type<bfloat4>(ushort4((*((const device uint4*)(prod + pBase + kOff))) >> sh));
        const uint2 g2 = as_type<uint2>(bfloat4(
            bfloat(float(ab.x) * ink2_sigmoid(float(gb.x))), bfloat(float(ab.y) * ink2_sigmoid(float(gb.y))),
            bfloat(float(ab.z) * ink2_sigmoid(float(gb.z))), bfloat(float(ab.w) * ink2_sigmoid(float(gb.w)))));
        const ushort s0L = ushort(src01), s1L = ushort(src01 >> 16);
        const bfloat4 ub = as_type<bfloat4>(uint2(simd_shuffle(g2.x, s0L), simd_shuffle(g2.y, s0L)));
        const bfloat4 vb = as_type<bfloat4>(uint2(simd_shuffle(g2.x, s1L), simd_shuffle(g2.y, s1L)));
        bytes_decode_mma_4x_bf16(acc0, s0, c0, esc, offs, wrow0, s * 32 + sub * 8, uint(BASE), ub, vb);
    }
    simdgroup_store(acc0, buf + ks * 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(thread_index_in_threadgroup); e < 64; e += int(threads_per_threadgroup.x)) {
        const int nl = e % 8, c = e / 8, n = nb0 + nl;
        if (c >= count || (!EVEN8 && (n < first0 || n >= N))) continue;
        const int at = nl * 8 + c;
        float v = buf[at]; for (int s = 1; s < SK; s++) v += buf[s * 64 + at];
        out[size_t(c) * N + n] = static_cast<OT>(v);
    }
} else if constexpr (NR == 3) {
    const int first0 = int(threadgroup_position_in_grid.x) * 24;
    const uint wrow0 = uint(first0 + fm);
    const uint sbDelta = uint(8 * NSB * 12), sbBase = wrow0 * uint(NSB * 12) + uint(sub * 2);
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma clang loop unroll(disable)
    for (int s = ks; s < NSB; s += SK) {
        const uint sb0 = sbBase + uint(s) * 12u;
        uint2 s0 = *((const device uint2*)(packed + sb0)); uint c0 = packed[sb0 + cOff];
        uint2 s1 = *((const device uint2*)(packed + sb0 + sbDelta)); uint c1 = packed[sb0 + sbDelta + cOff];
        const uint kOff = uint(s) * 32u;
        const bfloat4 ab = as_type<bfloat4>(ushort4((*((const device uint4*)(att + aBase + kOff))) >> sh));
        const bfloat4 gb = as_type<bfloat4>(ushort4((*((const device uint4*)(prod + pBase + kOff))) >> sh));
        const uint2 g2 = as_type<uint2>(bfloat4(
            bfloat(float(ab.x) * ink2_sigmoid(float(gb.x))), bfloat(float(ab.y) * ink2_sigmoid(float(gb.y))),
            bfloat(float(ab.z) * ink2_sigmoid(float(gb.z))), bfloat(float(ab.w) * ink2_sigmoid(float(gb.w)))));
        const ushort s0L = ushort(src01), s1L = ushort(src01 >> 16);
        const bfloat4 ub = as_type<bfloat4>(uint2(simd_shuffle(g2.x, s0L), simd_shuffle(g2.y, s0L)));
        const bfloat4 vb = as_type<bfloat4>(uint2(simd_shuffle(g2.x, s1L), simd_shuffle(g2.y, s1L)));
        const int k0 = s * 32 + sub * 8;
        bytes_decode_mma_4x_bf16(acc0, s0, c0, esc, offs, wrow0, k0, uint(BASE), ub, vb);
        s0 = *((const device uint2*)(packed + sb0 + 2u * sbDelta)); c0 = packed[sb0 + 2u * sbDelta + cOff];
        bytes_decode_mma_4x_bf16(acc1, s1, c1, esc, offs, wrow0 + 8u, k0, uint(BASE), ub, vb);
        bytes_decode_mma_4x_bf16(acc2, s0, c0, esc, offs, wrow0 + 16u, k0, uint(BASE), ub, vb);
    }
    threadgroup float buf[SK * 192];
    threadgroup float* mine = buf + ks * 192;
    simdgroup_store(acc0, mine, 8); simdgroup_store(acc1, mine + 64, 8); simdgroup_store(acc2, mine + 128, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(thread_index_in_threadgroup); e < 192; e += int(threads_per_threadgroup.x)) {
        const int h = e >> 6, le = e & 63, nl = le % 8, c = le / 8;
        if (c >= count) continue;
        const int n = first0 + h * 8 + nl;
        const int at = h * 64 + nl * 8 + c;
        float v = buf[at]; for (int s = 1; s < SK; s++) v += buf[s * 192 + at];
        out[size_t(c) * N + n] = static_cast<OT>(v);
    }
} else {
    constexpr bool EVEN16 = (N % 16 == 0);
    const int first0 = int(threadgroup_position_in_grid.x) * 16;
    const int nb0 = EVEN16 ? first0 : min(first0, N - 8);
    const int nb1 = EVEN16 ? (first0 + 8) : ((first0 + 8 < N) ? min(first0 + 8, N - 8) : nb0);
    const uint wrow0 = uint(nb0 + fm), rowDelta = EVEN16 ? 8u : uint(nb1 - nb0);
    const uint sbDelta = EVEN16 ? uint(8 * NSB * 12) : rowDelta * uint(NSB * 12);
    const uint sbBase = wrow0 * uint(NSB * 12) + uint(sub * 2);
    threadgroup float buf[SK * 128];
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma clang loop unroll(disable)
    for (int s = ks; s < NSB; s += SK) {
        const uint sb0 = sbBase + uint(s) * 12u;
        const uint2 s0 = *((const device uint2*)(packed + sb0));
        const uint c0 = packed[sb0 + cOff];
        const uint2 s1 = *((const device uint2*)(packed + sb0 + sbDelta));
        const uint c1 = packed[sb0 + sbDelta + cOff];
        const uint kOff = uint(s) * 32u;
        const bfloat4 ab = as_type<bfloat4>(ushort4((*((const device uint4*)(att + aBase + kOff))) >> sh));
        const bfloat4 gb = as_type<bfloat4>(ushort4((*((const device uint4*)(prod + pBase + kOff))) >> sh));
        const uint2 g2 = as_type<uint2>(bfloat4(
            bfloat(float(ab.x) * ink2_sigmoid(float(gb.x))), bfloat(float(ab.y) * ink2_sigmoid(float(gb.y))),
            bfloat(float(ab.z) * ink2_sigmoid(float(gb.z))), bfloat(float(ab.w) * ink2_sigmoid(float(gb.w)))));
        const ushort s0L = ushort(src01), s1L = ushort(src01 >> 16);
        const bfloat4 ub = as_type<bfloat4>(uint2(simd_shuffle(g2.x, s0L), simd_shuffle(g2.y, s0L)));
        const bfloat4 vb = as_type<bfloat4>(uint2(simd_shuffle(g2.x, s1L), simd_shuffle(g2.y, s1L)));
        bytes_decode_mma_2x4_bf16(acc0, acc1, s0, c0, s1, c1, esc, offs, wrow0, wrow0 + rowDelta, s * 32 + sub * 8, uint(BASE), ub, vb);
    }
    threadgroup float* mine0 = buf + ks * 128;
    simdgroup_store(acc0, mine0, 8); simdgroup_store(acc1, mine0 + 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int countE = att_shape[0], first0E = int(threadgroup_position_in_grid.x) * 16, first1E = first0E + 8;
    const bool has1E = EVEN16 || (first1E < N);
    const int nb0E = EVEN16 ? first0E : min(first0E, N - 8);
    const int nb1E = EVEN16 ? first1E : (has1E ? min(first1E, N - 8) : nb0E);
    for (int e = int(thread_index_in_threadgroup); e < 128; e += int(threads_per_threadgroup.x)) {
        const int h = e >> 6, le = e & 63, nl = le % 8, c = le / 8;
        if (c >= countE || (h == 1 && !has1E)) continue;
        const int first = h == 0 ? first0E : first1E, nb = h == 0 ? nb0E : nb1E, n = nb + nl;
        if (!EVEN16 && (n < first || n >= N)) continue;
        const int at = h * 64 + nl * 8 + c;
        float v = buf[at]; for (int s = 1; s < SK; s++) v += buf[s * 128 + at];
        out[size_t(c) * N + n] = static_cast<OT>(v);
    }
}
""",
        header: transformedHeader)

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
    @TaskLocal public static var override: Bool? = nil
    public static var active: Bool { override ?? enabled }

    /// Minimum weight elements before a segmented/transformed bank uses coded storage (512 KB raw).
    static let minimumSegmentedElements = 262_144

    /// Hardware-tuned dispatch modes for multi-row coded projections (`R = 2 ... 8`).
    /// Safe `#213` M5 Max defaults until `warm(_:)` runs the one-time GPU micro-autotuner.
    enum SegMode: Int {
        case nr1Shuf1 = 0
        case nr1Shuf0 = 1
        case nr2Shuf1 = 2
        case nr2Shuf0 = 3
        case nr3Shuf0 = 4
    }
    enum OGMode: Int {
        case fusedNR1 = 0
        case fusedNR2 = 1
        case fusedNR3 = 2
        case sep = 3
    }
    static let autotuneEnabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_AUTOTUNE"] != "0"
    nonisolated(unsafe) static var tunedQKV24: SegMode = .nr2Shuf1
    nonisolated(unsafe) static var tunedQKV58: SegMode = .nr2Shuf0
    nonisolated(unsafe) static var tunedOR24: OGMode = .fusedNR1
    nonisolated(unsafe) static var tunedOSep: SegMode = .nr1Shuf1
    nonisolated(unsafe) private static var hardwareTuned = false

    private static let lock = NSLock()
    nonisolated(unsafe) private static var codes:
        [ObjectIdentifier: (MLXArray, Inkling2BytesRows?)] = [:]
    nonisolated(unsafe) private static var banks:
        [[ObjectIdentifier]: ([MLXArray], Inkling2BytesRows?)] = [:]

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

    /// Code for `w`, built on first use; the weight is retained with it so its identity stays unique.
    public static func coded(_ w: MLXArray) -> Inkling2BytesRows? {
        lock.withLock {
            let id = ObjectIdentifier(w)
            if let entry = codes[id] { return entry.1 }
            let built = try? Inkling2BytesRows(w)
            codes[id] = (w, built)
            return built
        }
    }

    /// Concatenated coded bank for `weights` (1 ... 8 BF16 `[N_i, K]` matrices sharing `K`),
    /// keyed by the sequence of weight object identities. Built once and retained alongside the
    /// source weights.
    static func codedBank(_ weights: [MLXArray]) -> Inkling2BytesRows? {
        let key = weights.map { ObjectIdentifier($0) }
        if let hit = lock.withLock({ banks[key] }) { return hit.1 }
        let combined = weights.count == 1 ? weights[0] : concatenated(weights, axis: 0)
        let built = try? Inkling2BytesRows(combined)
        return lock.withLock {
            if let hit = banks[key] { return hit.1 }
            banks[key] = (weights, built)
            return built
        }
    }

    /// Pre-encodes all BF16 attention input/output projections (and router/gate banks) of `model`
    /// on the GPU during `LanguageModel.prepare()` with batched bit-exact verification, then runs
    /// a one-time hardware micro-autotuner directly on the host GPU.
    static func warm(_ model: Inkling2Model) {
        guard active, Inkling2Kernels.narrowOperands else { return }
        struct QKVTuneEntry {
            let weights: [MLXArray]
            let segments: [Inkling2Kernels.Segment]
            let k: Int
        }
        struct OTuneEntry {
            let weight: MLXArray
            let pntot: Int
            let go: Int
        }
        var qkvEntries: [QKVTuneEntry] = []
        var oEntries: [OTuneEntry] = []
        var cbSteps: [(qkv: QKVTuneEntry, o: OTuneEntry)] = []
        var candidates: [[MLXArray]] = []
        candidates.reserveCapacity(model.model.layers.count * 5)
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
            var attnSrcs: [Int] = [0, 0, 0, 0, 1]
            if layer.isFull,
                let kc = attn.keyConvolution as? Inkling2DynamicShortConvolution,
                let vc = attn.valueConvolution as? Inkling2DynamicShortConvolution
            {
                attnInputs.append(kc.weightProjection); attnSrcs.append(1)
                attnInputs.append(v); attnSrcs.append(2)
                attnInputs.append(vc.weightProjection); attnSrcs.append(2)
            } else {
                attnInputs.append(v); attnSrcs.append(2)
            }
            var qkvTotal = 0
            var layerQKV: QKVTuneEntry? = nil
            if attnInputs.allSatisfy({ $0.dtype == .bfloat16 && $0.ndim == 2 && $0.dim(1) % 32 == 0 })
            {
                qkvTotal = attnInputs.reduce(0) { $0 + $1.dim(0) }
                if qkvTotal * attnInputs[0].dim(1) >= minimumSegmentedElements {
                    candidates.append(attnInputs)
                    if qkvEntries.count < 12 {
                        let segs = zip(attnSrcs, attnInputs).map { Inkling2Kernels.Segment(input: $0, weight: $1) }
                        let entry = QKVTuneEntry(weights: attnInputs, segments: segs, k: attnInputs[0].dim(1))
                        qkvEntries.append(entry)
                        layerQKV = entry
                    }
                }
            }
            if o.dtype == .bfloat16 && o.ndim == 2 && o.dim(1) % 32 == 0
                && o.dim(0) * o.dim(1) >= minimumSegmentedElements
            {
                candidates.append([o])
                let go = q.dim(0) + r.dim(0) + s.dim(0)
                if oEntries.count < 16, qkvTotal >= go + o.dim(1), go % 8 == 0, qkvTotal % 8 == 0 {
                    let oEntry = OTuneEntry(weight: o, pntot: qkvTotal, go: go)
                    oEntries.append(oEntry)
                    if let qkv = layerQKV, cbSteps.count < 12, o.dim(0) == qkv.k {
                        cbSteps.append((qkv, oEntry))
                    }
                }
            }
            let rw = Inkling2Kernels.halfCopiesForRouter(layer.mlp.router.weight)
            if rw.dtype == .bfloat16 && rw.ndim == 2 && rw.dim(1) % 32 == 0
                && rw.dim(0) * rw.dim(1) >= minimumSegmentedElements
            {
                candidates.append([rw])
            }
            if let controllers = layer.controllers {
                let downs = [controllers.query.down, controllers.key.down, controllers.value.down]
                if downs.allSatisfy({ $0.dtype == .bfloat16 && $0.ndim == 2 && $0.dim(1) % 32 == 0 })
                {
                    let total = downs.reduce(0) { $0 + $1.dim(0) }
                    if total * downs[0].dim(1) >= minimumSegmentedElements {
                        candidates.append(downs)
                    }
                }
                let md = controllers.mlp.down
                if md.dtype == .bfloat16 && md.ndim == 2 && md.dim(1) % 32 == 0
                    && md.dim(0) * md.dim(1) >= minimumSegmentedElements
                {
                    candidates.append([md])
                }
            }
        }
        var idx = 0
        while idx < candidates.count {
            let end = min(idx + 12, candidates.count)
            do {
                var pending: [(key: [ObjectIdentifier], weights: [MLXArray], combined: MLXArray)] = []
                pending.reserveCapacity(end - idx)
                for weights in candidates[idx ..< end] {
                    let key = weights.map { ObjectIdentifier($0) }
                    if lock.withLock({ banks[key] != nil }) { continue }
                    let combined = weights.count == 1 ? weights[0] : concatenated(weights, axis: 0)
                    pending.append((key, weights, combined))
                }
                if !pending.isEmpty {
                    let built = Inkling2BytesRows.encodeBatch(pending.map(\.combined))
                    lock.withLock {
                        for (entry, bank) in zip(pending, built) where banks[entry.key] == nil {
                            banks[entry.key] = (entry.weights, bank)
                        }
                    }
                }
            }
            Memory.clearCache()
            idx = end
        }
        Memory.clearCache()

        // One-time load-time GPU micro-autotuner on real full-scale weights (cold DRAM >> SLC).
        guard autotuneEnabled, model.model.layers.count >= 12,
            qkvEntries.count >= 12, oEntries.count >= 12
        else { return }
        let shouldTune = lock.withLock { () -> Bool in
            if hardwareTuned { return false }
            hardwareTuned = true
            return true
        }
        guard shouldTune else { return }

        let r = 3
        func exactBitDiffs(_ a: MLXArray, _ b: MLXArray) -> Int {
            let d = (a.view(dtype: .uint16) .!= b.view(dtype: .uint16)).sum()
            eval(d)
            return d.item(Int.self)
        }
        func raceMedian(count: Int, warmupCheck: (Int) -> Bool, run: (Int) -> Void) -> [Double?] {
            var valid = [Bool](repeating: false, count: count)
            for i in 0 ..< count { valid[i] = warmupCheck(i) }
            var samples = [[Double]](repeating: [], count: count)
            for _ in 0 ..< 5 {
                for i in 0 ..< count where valid[i] {
                    let t0 = CFAbsoluteTimeGetCurrent()
                    run(i)
                    samples[i].append((CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
                }
            }
            return samples.map { $0.isEmpty ? nil : $0.sorted()[$0.count / 2] }
        }

        // Race P1: QKV (12 real banks = ~360 MB cold DRAM) at R = 3
        let qkvK = qkvEntries[0].k
        let qx0 = MLXArray.ones([r, qkvK], dtype: .bfloat16) * Float(0.25)
        let qx1 = MLXArray.ones([r, qkvK], dtype: .bfloat16) * Float(0.125)
        let qx2 = MLXArray.ones([r, qkvK], dtype: .bfloat16) * Float(-0.125)
        eval(qx0, qx1, qx2)
        let qkvInputs = [qx0, qx1, qx2]
        let qkvModes: [SegMode] = [.nr2Shuf1, .nr2Shuf0, .nr3Shuf0, .nr1Shuf1, .nr1Shuf0]
        func runQKV(_ mode: SegMode) -> [MLXArray]? {
            var outs: [MLXArray] = []; outs.reserveCapacity(qkvEntries.count)
            for e in qkvEntries {
                guard let y = segmentedProduct(qkvInputs, e.segments, outType: .bfloat16, forceMode: mode)
                else { return nil }
                outs.append(y)
            }
            eval(outs); return outs
        }
        var qkvRef: MLXArray?
        let qkvTimes = raceMedian(count: qkvModes.count, warmupCheck: { i in
            guard let out = runQKV(qkvModes[i]), let first = out.first else { return false }
            if i == 0 { qkvRef = first; return true }
            return qkvRef.map { exactBitDiffs($0, first) == 0 } ?? false
        }, run: { i in _ = runQKV(qkvModes[i]) })
        var best24Idx = 0
        var best24Ms = qkvTimes[0] ?? Double.greatestFiniteMagnitude
        for i in 1 ..< qkvModes.count {
            if let t = qkvTimes[i], t < best24Ms { best24Ms = t; best24Idx = i }
        }
        tunedQKV24 = qkvModes[best24Idx]
        var best58Idx = 1 // .nr2Shuf0 (first SHUF=false candidate)
        var best58Ms = qkvTimes[1] ?? Double.greatestFiniteMagnitude
        for i in [2, 4] {
            if let t = qkvTimes[i], t < best58Ms { best58Ms = t; best58Idx = i }
        }
        tunedQKV58 = qkvModes[best58Idx]

        // Race P2: O (16 real banks = ~170 MB cold DRAM) at R = 3
        let oWidth = oEntries[0].weight.dim(1)
        let attIn = MLXArray.ones([r, oWidth], dtype: .bfloat16) * Float(0.25)
        var prodCache: [Int: MLXArray] = [:]
        for e in oEntries where prodCache[e.pntot] == nil {
            prodCache[e.pntot] = MLXArray.ones([r, e.pntot], dtype: .bfloat16) * Float(0.2)
        }
        eval([attIn] + Array(prodCache.values))
        let prodsByEntry = oEntries.map { prodCache[$0.pntot]! }
        let oSegsByEntry = oEntries.map { [Inkling2Kernels.Segment(input: 0, weight: $0.weight)] }
        let oCanNR3 = oEntries.allSatisfy { $0.weight.dim(0) % 24 == 0 }
        let sepModes: [SegMode] = [.nr1Shuf1, .nr1Shuf0, .nr2Shuf0, .nr3Shuf0]
        func runOCand(_ cand: Int) -> [MLXArray]? {
            var outs: [MLXArray] = []; outs.reserveCapacity(oEntries.count)
            for (idx, e) in oEntries.enumerated() {
                let prod = prodsByEntry[idx]
                if cand == 0 {
                    guard let y = outputGateProduct(attended: attIn, products: prod, offset: e.go, weight: e.weight, outType: .bfloat16, forceMode: .fusedNR1)
                    else { return nil }
                    outs.append(y)
                } else if cand == 1 {
                    guard let y = outputGateProduct(attended: attIn, products: prod, offset: e.go, weight: e.weight, outType: .bfloat16, forceMode: .fusedNR2)
                    else { return nil }
                    outs.append(y)
                } else if cand == 2 {
                    guard oCanNR3,
                        let y = outputGateProduct(attended: attIn, products: prod, offset: e.go, weight: e.weight, outType: .bfloat16, forceMode: .fusedNR3)
                    else { return nil }
                    outs.append(y)
                } else {
                    let sepMode = sepModes[cand - 3]
                    let gated = Inkling2Kernels.outputGateVec4Kernel(
                        [attIn, prod],
                        template: [("T", DType.bfloat16), ("W", oWidth), ("NTOT", e.pntot), ("GO", e.go)],
                        grid: (((oWidth / 4 + 63) / 64) * 64, r, 1), threadGroup: (64, 1, 1),
                        outputShapes: [[r, oWidth]], outputDTypes: [.bfloat16])[0]
                    guard let y = segmentedProduct([gated], oSegsByEntry[idx], outType: .bfloat16, forceMode: sepMode)
                    else { return nil }
                    outs.append(y)
                }
            }
            eval(outs); return outs
        }
        var oRef: MLXArray?
        let oTimes = raceMedian(count: 3 + sepModes.count, warmupCheck: { c in
            guard let out = runOCand(c), let first = out.first else { return false }
            if c == 0 { oRef = first; return true }
            return oRef.map { exactBitDiffs($0, first) == 0 } ?? false
        }, run: { c in _ = runOCand(c) })
        var bestSepIdx = 0
        var bestSepMs = oTimes[3] ?? Double.greatestFiniteMagnitude
        for j in 1 ..< sepModes.count {
            if let t = oTimes[3 + j], t < bestSepMs { bestSepMs = t; bestSepIdx = j }
        }
        tunedOSep = sepModes[bestSepIdx]
        var bestOIdx = 0
        var bestOMs = oTimes[0] ?? Double.greatestFiniteMagnitude
        for c in 1 ..< (3 + sepModes.count) {
            if let t = oTimes[c], t < bestOMs { bestOMs = t; bestOIdx = c }
        }
        tunedOR24 = bestOIdx == 0 ? .fusedNR1 : bestOIdx == 1 ? .fusedNR2 : bestOIdx == 2 ? .fusedNR3 : .sep

        // Race CB: #213 flat (ops=40, stride=4) vs asymmetric (first=3, ops=400) on 24 chained layers
        if Inkling2EarlySubmit.verifyStrideEnv == nil, Inkling2EarlySubmit.firstFlush == nil,
            !Inkling2Model.mtpCommandBufferOperationsEnvSet, cbSteps.count >= 12
        {
            let cbOSegs = cbSteps.map { [Inkling2Kernels.Segment(input: 0, weight: $0.o.weight)] }
            func runCB(_ asymmetric: Bool) -> MLXArray? {
                let limits = GPU.CommandBufferLimits(operations: asymmetric ? 400 : 40, megabytes: 1 << 20)
                return GPU.withCommandBufferLimits(limits) {
                    var cur = qx0
                    for step in 0 ..< 24 {
                        let i = step % cbSteps.count
                        let item = cbSteps[i]
                        guard let y = segmentedProduct([cur, cur, cur], item.qkv.segments, outType: .bfloat16)
                        else { return nil }
                        let g = Inkling2Kernels.outputGateVec4Kernel(
                            [attIn, y],
                            template: [("T", DType.bfloat16), ("W", oWidth), ("NTOT", item.o.pntot), ("GO", item.o.go)],
                            grid: (((oWidth / 4 + 63) / 64) * 64, r, 1), threadGroup: (64, 1, 1),
                            outputShapes: [[r, oWidth]], outputDTypes: [.bfloat16])[0]
                        guard let next = segmentedProduct([g], cbOSegs[i], outType: .bfloat16)
                        else { return nil }
                        cur = next
                        let visit = step + 1
                        if asymmetric {
                            if visit == 3 { asyncEval(cur) }
                        } else if visit % 4 == 0 && visit < 24 {
                            asyncEval(cur)
                        }
                    }
                    eval(cur)
                    return cur
                }
            }
            var cbRef: MLXArray?
            let cbTimes = raceMedian(count: 2, warmupCheck: { c in
                guard let out = runCB(c == 1) else { return false }
                if c == 0 { cbRef = out; return true }
                return cbRef.map { exactBitDiffs($0, out) == 0 } ?? false
            }, run: { c in _ = runCB(c == 1) })
            if let tBase = cbTimes[0], let tAsym = cbTimes[1] {
                Inkling2EarlySubmit.tunedAsymmetricCB = tAsym < tBase * 0.995
            }
        }

        // Race L1/L2/L3/L4 in Inkling2KernelsLayer using 3 real QKV packed banks (~90 MB) for SLC flush.
        let flushPacked = qkvEntries.prefix(3).compactMap { codedBank($0.weights)?.packed }
        Inkling2Kernels.tuneLayerKernels(model, flushWeights: flushPacked)
        Memory.clearCache()
    }

    /// Coded replacement for `Inkling2Kernels.segmentedProduct` (1 ... 8 BF16 rows, BF16 weights).
    /// Returns nil when off or not covered so the caller falls back to the raw kernel.
    static func segmentedProduct(
        _ inputs: [MLXArray], _ segments: [Inkling2Kernels.Segment], outType: DType,
        forceMode: SegMode? = nil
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
        guard let bank = codedBank(weights) else { return nil }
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

        let mode: SegMode
        if let fm = forceMode {
            mode = fm
        } else if total >= 4096 {
            mode = rows <= 4 ? tunedQKV24 : tunedQKV58
        } else if total >= 1024 {
            mode = tunedOSep
        } else {
            mode = .nr1Shuf1
        }
        let nr: Int
        let shuf: Bool
        switch mode {
        case .nr1Shuf1:
            nr = 1; shuf = rows <= 4
        case .nr1Shuf0:
            nr = 1; shuf = false
        case .nr2Shuf1:
            nr = 2; shuf = rows <= 4
        case .nr2Shuf0:
            nr = 2; shuf = false
        case .nr3Shuf0:
            nr = 3; shuf = false
        }
        let tiles = sizes.map { ($0 + 8 * nr - 1) / (8 * nr) }.reduce(0, +)
        let key = LaunchKey(
            kind: 2, k: k, rows: rows, total: total, base: bank.base, sk: sk,
            sizesHash: sizesHash, sourcesHash: sourcesHash,
            flags: (outType == .float32 ? 1 : 0) + (nr << 1) + (shuf ? 16 : 0)
                + (segments.count << 12))
        let launch = launches.launch(key) {
            var template: [(String, any KernelTemplateArg)] = [
                ("T", DType.bfloat16), ("OT", outType), ("K", k), ("SK", sk),
                ("NSEG", segments.count), ("NTOT", total), ("BASE", bank.base),
                ("NR", nr), ("SHUF", shuf),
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
        return launch(xs + bankArrays)[0]
    }

    /// Fused `outputGate` + coded BF16 `oProj` for `1 ... 4` BF16 rows (`NR = 1, 2, 3`),
    /// preserving `#213`'s `NR = 1` for `rows == 1` and returning `nil` when hardware tuning
    /// selects the separate `outputGateVec4` + coded `O` path for `rows = 2 ... 4`.
    static func outputGateProduct(
        attended: MLXArray, products: MLXArray, offset: Int, weight: MLXArray, outType: DType,
        forceMode: OGMode? = nil
    ) -> MLXArray? {
        let mode = forceMode ?? (attended.dim(0) == 1 ? .fusedNR1 : tunedOR24)
        if mode == .sep { return nil }
        guard active, Inkling2Kernels.narrowOperands,
            attended.ndim == 2, products.ndim == 2,
            attended.dtype == .bfloat16, products.dtype == .bfloat16,
            weight.ndim == 2, weight.dtype == .bfloat16
        else { return nil }
        let (rows, k) = (attended.dim(0), attended.dim(1))
        let n = weight.dim(0)
        let pntot = products.dim(1)
        guard (1 ... 4).contains(rows), products.dim(0) == rows,
            weight.dim(1) == k, k % 32 == 0, k >= 32, n >= 8,
            offset >= 0, offset % 8 == 0, pntot % 8 == 0, offset + k <= pntot,
            n * k >= minimumSegmentedElements
        else { return nil }
        let opt = Inkling2Kernels.operandType(x: .bfloat16, weight: .bfloat16, dense: true)
        guard opt == .bfloat16, let bank = codedBank([weight]) else { return nil }
        let sk = Inkling2Kernels.segmentedSplitK(k, outputs: n)
        let nr = mode == .fusedNR1 ? 1 : (mode == .fusedNR3 && n % 24 == 0 ? 3 : 2)
        let tiles = (n + 8 * nr - 1) / (8 * nr)
        let key = LaunchKey(
            kind: 4, k: k, rows: rows, total: n, base: bank.base, sk: sk,
            sizesHash: pntot, sourcesHash: offset,
            flags: (outType == .float32 ? 1 : 0) + (nr << 1))
        let launch = launches.launch(key) {
            Inkling2BytesRows.outputGateSegmentedKernel.prepare(
                template: [
                    ("OT", outType), ("N", n), ("K", k), ("SK", sk),
                    ("BASE", bank.base), ("PNTOT", pntot), ("GO", offset), ("NR", nr),
                ],
                grid: (tiles * 32 * sk, 1, 1), threadGroup: (32 * sk, 1, 1),
                outputShapes: [[rows, n]], outputDTypes: [outType])
        }
        return launch([attended, products, bank.packed, bank.escapes, bank.rowOffsets])[0]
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
