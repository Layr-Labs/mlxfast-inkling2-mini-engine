// Row-exact gemv over `Inkling2Bytes.Code` (research; not wired into the model).
import Foundation
import MLX

/// Matrix-vector products for 1 to 8 vectors whose rows are bit-identical to the same kernel reading
/// the raw BF16 matrix, and to MLX's single-vector gemv on that row alone (the `ModelOptRowExact`
/// geometry: SM 1, SN 32, TN 4, TM 4, BN 1, BM 4 or 8; one accumulator set per vector). Only the
/// load of each weight differs: two BF16 values are rebuilt per 32-bit operation from the
/// sign|mantissa bytes and the exponent codes, escaped exponents are patched by the lanes that have
/// one (row offsets + one simd prefix sum per iteration for the four rows). The products and their
/// order are unchanged, so the bits are too.
extension Inkling2Bytes {
    static let loopHeader = """
        constexpr int SN = 32;
        constexpr int TN = 4;
        constexpr int TM = 4;
        constexpr int blockM = BM * TM;
        constexpr int blockN = SN * TN;
        constexpr int N4 = (N + 3) / 4 * 4;
        constexpr int n_iter = K / blockN;
        constexpr uint ESC = (1u << KB) - 1u;
        constexpr uint EBASE2 = uint(EBASE) * 0x10001u;
        const uint simd_gid = simdgroup_index_in_threadgroup;
        const int thrN = int(thread_index_in_simdgroup);
        const int out_row = int(threadgroup_position_in_grid.x) * blockM + int(simd_gid) * TM;
        if (out_row >= N4) {
            return;
        }
        const size_t rgrp = size_t(out_row) >> 2;
        uint run[TM];
        for (int tm = 0; tm < TM; tm++) {
            run[tm] = row_off[out_row + tm];
        }
        int bn = thrN * TN;
        """

    /// Decodes this lane's 16 weights of iteration `i` into `pairs[tm][0/1]` (two BF16 per uint).
    static let decodeStep = """
            const size_t lane = (rgrp * (K / 128) + size_t(i)) * 32 + size_t(thrN);
            const uint4 smv = ((const device uint4*)sm)[lane];
            uint ch[4];
            if (KB == 3) {
                const device ushort* cp = ((const device ushort*)codes) + lane * 3;
                const uint lo = uint(cp[0]) | (uint(cp[1]) << 16);
                const uint hi = uint(cp[2]);
                ch[0] = lo & 0xFFFu;
                ch[1] = (lo >> 12) & 0xFFFu;
                ch[2] = ((lo >> 24) | (hi << 8)) & 0xFFFu;
                ch[3] = hi >> 4;
            } else {
                const uint2 c2 = ((const device uint2*)codes)[lane];
                ch[0] = c2.x & 0xFFFFu;
                ch[1] = c2.x >> 16;
                ch[2] = c2.y & 0xFFFFu;
                ch[3] = c2.y >> 16;
            }
            uint m[4];
            uint packed = 0;
            for (int tm = 0; tm < TM; tm++) {
                m[tm] = 0;
                for (int tn = 0; tn < TN; tn++) {
                    m[tm] |= (((ch[tm] >> (KB * tn)) & ESC) == ESC ? 1u : 0u) << tn;
                }
                packed |= popcount(m[tm]) << (8 * tm);
            }
            uint pre = 0;
            uint tot = 0;
            if (KB == 3 || simd_any(packed != 0)) {
                pre = simd_prefix_exclusive_sum(packed);
                tot = simd_sum(packed);
            }
            uint pairs[4][2];
            for (int tm = 0; tm < TM; tm++) {
                const uint smw = smv[tm];
                const uint c = ch[tm];
                const uint s01 = (smw & 0xFFu) | ((smw & 0xFF00u) << 8);
                const uint s23 = ((smw >> 16) & 0xFFu) | ((smw >> 8) & 0xFF0000u);
                const uint e01 = ((c & ESC) | (((c >> KB) & ESC) << 16)) + EBASE2;
                const uint e23 = (((c >> (2 * KB)) & ESC) | (((c >> (3 * KB)) & ESC) << 16)) + EBASE2;
                uint p01 = ((s01 & 0x00800080u) << 8) | (s01 & 0x007F007Fu) | (e01 << 7);
                uint p23 = ((s23 & 0x00800080u) << 8) | (s23 & 0x007F007Fu) | (e23 << 7);
                if (m[tm] != 0u) {
                    uint r = run[tm] + ((pre >> (8 * tm)) & 0xFFu);
                    for (int tn = 0; tn < TN; tn++) {
                        if ((m[tm] >> tn) & 1u) {
                            const uint e = uint(esc[r]);
                            r++;
                            const uint sh = 7u + 16u * uint(tn & 1);
                            if (tn < 2) {
                                p01 = (p01 & ~(0xFFu << sh)) | (e << sh);
                            } else {
                                p23 = (p23 & ~(0xFFu << sh)) | (e << sh);
                            }
                        }
                    }
                }
                pairs[tm][0] = p01;
                pairs[tm][1] = p23;
                run[tm] += (tot >> (8 * tm)) & 0xFFu;
            }
        """

    private static let productKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_gemv",
        inputNames: ["sm", "codes", "esc", "row_off", "in_vec"],
        outputNames: ["out_vec"],
        source: loopHeader + """
            thread float result[V][TM];
            for (int v = 0; v < V; v++) {
                for (int tm = 0; tm < TM; tm++) {
                    result[v][tm] = 0;
                }
            }
            thread T inter[TN];
            thread float v_coeff[V][TN];
            for (int i = 0; i < n_iter; ++i) {
                for (int v = 0; v < V; v++) {
                    for (int tn = 0; tn < TN; tn++) {
                        v_coeff[v][tn] = static_cast<float>(in_vec[v * K + bn + tn]);
                    }
                }
            """ + decodeStep + """
                    for (int tm = 0; tm < TM; tm++) {
                        inter[0] = as_type<T>(ushort(pairs[tm][0] & 0xFFFFu));
                        inter[1] = as_type<T>(ushort(pairs[tm][0] >> 16));
                        inter[2] = as_type<T>(ushort(pairs[tm][1] & 0xFFFFu));
                        inter[3] = as_type<T>(ushort(pairs[tm][1] >> 16));
                        for (int v = 0; v < V; v++) {
                            for (int tn = 0; tn < TN; tn++) {
                                result[v][tm] += inter[tn] * v_coeff[v][tn];
                            }
                        }
                    }
                    bn += blockN;
                }
                for (int v = 0; v < V; v++) {
                    for (int tm = 0; tm < TM; tm++) {
                        for (ushort sn = (SN / 2); sn >= 1; sn >>= 1) {
                            result[v][tm] += simd_shuffle_down(result[v][tm], sn);
                        }
                    }
                }
                if (thrN == 0) {
                    for (int v = 0; v < V; v++) {
                        for (int tm = 0; tm < TM; tm++) {
                            if (out_row + tm < N) {
                                out_vec[v * N + out_row + tm] = static_cast<T>(result[v][tm]);
                            }
                        }
                    }
                }
                """)

    private static let decodeKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_decode",
        inputNames: ["sm", "codes", "esc", "row_off"],
        outputNames: ["out"],
        source: loopHeader + """
            for (int i = 0; i < n_iter; ++i) {
            """ + decodeStep + """
                    for (int tm = 0; tm < TM; tm++) {
                        if (out_row + tm < N) {
                            device ushort* dst = ((device ushort*)out) + size_t(out_row + tm) * K + bn;
                            dst[0] = ushort(pairs[tm][0] & 0xFFFFu);
                            dst[1] = ushort(pairs[tm][0] >> 16);
                            dst[2] = ushort(pairs[tm][1] & 0xFFFFu);
                            dst[3] = ushort(pairs[tm][1] >> 16);
                        }
                    }
                    bn += blockN;
                }
                """)

    /// The same kernel's raw-BF16 load (the reference the coded product must equal bit for bit).
    private static let rawKernel = MLXFast.metalKernel(
        name: "inkling2_bytes_gemv_raw",
        inputNames: ["mat", "in_vec"],
        outputNames: ["out_vec"],
        source: """
            constexpr int SN = 32;
            constexpr int TN = 4;
            constexpr int TM = 4;
            constexpr int blockM = BM * TM;
            constexpr int blockN = SN * TN;
            constexpr int n_iter = K / blockN;
            const uint simd_gid = simdgroup_index_in_threadgroup;
            const int thrN = int(thread_index_in_simdgroup);
            int out_row = int(threadgroup_position_in_grid.x) * blockM + int(simd_gid) * TM;
            if (out_row >= N) {
                return;
            }
            out_row = out_row + TM <= N ? out_row : N - TM;
            const device auto* rows = mat + size_t(out_row) * K;
            thread float result[V][TM];
            for (int v = 0; v < V; v++) {
                for (int tm = 0; tm < TM; tm++) {
                    result[v][tm] = 0;
                }
            }
            thread T inter[TN];
            thread float v_coeff[V][TN];
            int bn = thrN * TN;
            for (int i = 0; i < n_iter; ++i) {
                for (int v = 0; v < V; v++) {
                    for (int tn = 0; tn < TN; tn++) {
                        v_coeff[v][tn] = static_cast<float>(in_vec[v * K + bn + tn]);
                    }
                }
                int mat_offset = 0;
                for (int tm = 0; tm < TM; tm++) {
                    for (int tn = 0; tn < TN; tn++) {
                        inter[tn] = static_cast<T>(rows[mat_offset + bn + tn]);
                    }
                    for (int v = 0; v < V; v++) {
                        for (int tn = 0; tn < TN; tn++) {
                            result[v][tm] += inter[tn] * v_coeff[v][tn];
                        }
                    }
                    mat_offset += K;
                }
                bn += blockN;
            }
            for (int v = 0; v < V; v++) {
                for (int tm = 0; tm < TM; tm++) {
                    for (ushort sn = (SN / 2); sn >= 1; sn >>= 1) {
                        result[v][tm] += simd_shuffle_down(result[v][tm], sn);
                    }
                }
            }
            if (thrN == 0) {
                for (int v = 0; v < V; v++) {
                    for (int tm = 0; tm < TM; tm++) {
                        out_vec[v * N + out_row + tm] = static_cast<T>(result[v][tm]);
                    }
                }
            }
            """)

    static func simdgroups(_ n: Int) -> Int { n >= 4096 ? 8 : 4 }

    /// Decodes `code` to its BF16 `[N, K]` matrix on the GPU (the load-time proof uses this).
    public static func decode(_ code: Code) -> MLXArray {
        let bm = simdgroups(code.rows)
        let groups = (code.paddedRows + 4 * bm - 1) / (4 * bm)
        return decodeKernel(
            [code.signMantissa, code.codes, code.escapes, code.rowOffsets],
            template: [
                ("BM", bm), ("K", code.columns), ("N", code.rows), ("KB", code.exponentBits),
                ("EBASE", code.base),
            ],
            grid: (groups * 32, 1, bm), threadGroup: (32, 1, bm),
            outputShapes: [[code.rows, code.columns]], outputDTypes: [.bfloat16])[0]
    }

    /// `vectors . W^T` (`vectors` BF16 `[V, K]`, 1 ... 8 rows per dispatch, chunked above) from the
    /// code; row v equals `rawProduct(W, vectors)[v]` and MLX's gemv of that row alone, bit for bit.
    public static func product(_ code: Code, vectors: MLXArray) -> MLXArray {
        precondition(
            vectors.ndim == 2 && vectors.dim(1) == code.columns && vectors.dtype == .bfloat16,
            "Inkling2Bytes.product needs BF16 [V, K]")
        if vectors.dim(0) > 8 {
            return concatenated(
                stride(from: 0, to: vectors.dim(0), by: 8).map {
                    product(code, vectors: vectors[$0 ..< min(vectors.dim(0), $0 + 8)])
                }, axis: 0)
        }
        let bm = simdgroups(code.rows)
        let groups = (code.paddedRows + 4 * bm - 1) / (4 * bm)
        return productKernel(
            [code.signMantissa, code.codes, code.escapes, code.rowOffsets, vectors],
            template: [
                ("T", DType.bfloat16), ("BM", bm), ("K", code.columns), ("N", code.rows),
                ("V", vectors.dim(0)), ("KB", code.exponentBits), ("EBASE", code.base),
            ],
            grid: (groups * 32, 1, bm), threadGroup: (32, 1, bm),
            outputShapes: [[vectors.dim(0), code.rows]], outputDTypes: [.bfloat16])[0]
    }

    /// The reference: the same kernel reading the raw BF16 `[N, K]` matrix (N >= 4, K % 128 == 0).
    public static func rawProduct(_ weight: MLXArray, vectors: MLXArray) -> MLXArray {
        precondition(vectors.ndim == 2 && vectors.dim(0) <= 8 && weight.dim(0) >= 4)
        let (n, k) = (weight.dim(0), weight.dim(1))
        let bm = simdgroups(n)
        let groups = (n + 4 * bm - 1) / (4 * bm)
        return rawKernel(
            [weight, vectors],
            template: [
                ("T", DType.bfloat16), ("BM", bm), ("K", k), ("N", n), ("V", vectors.dim(0)),
            ],
            grid: (groups * 32, 1, bm), threadGroup: (32, 1, bm),
            outputShapes: [[vectors.dim(0), n]], outputDTypes: [.bfloat16])[0]
    }

    /// Self-check used by the research harness: for each `matrices` entry, encodes with 3- and
    /// 4-bit codes, proves the GPU decode, and compares products for 1 ... 8 vectors with the raw
    /// kernel and with MLX's single-row gemv. Returns mismatching output count per check.
    public static func selfCheck(_ matrices: [(String, MLXArray)], seed: UInt64 = 1121) throws
        -> [String: Int]
    {
        var out = [String: Int]()
        for (label, w) in matrices {
            let k = w.dim(1)
            for bits in [3, 4] {
                let code = try encodeVerified(w, exponentBits: bits)
                var coded = 0
                var mlx = 0
                for v in [1, 2, 3, 4, 5, 8, 13] {
                    let x = MLXRandom.normal(
                        [v, k], key: MLXRandom.key(seed &+ UInt64(10 * v + bits))
                    )
                    .asType(.bfloat16)
                    let y = product(code, vectors: x)
                    let rawRows = v <= 8 ? rawProduct(w, vectors: x) : nil
                    if let rawRows {
                        coded += Int(
                            sum(
                                (y.view(dtype: .uint16) .!= rawRows.view(dtype: .uint16)).asType(
                                    .int32)
                            )
                            .item(Int32.self))
                    }
                    for r in 0 ..< v {
                        let one = matmul(x[r ..< r + 1], w.T)
                        mlx += Int(
                            sum(
                                (y[r ..< r + 1].view(dtype: .uint16) .!= one.view(dtype: .uint16))
                                    .asType(.int32)
                            )
                            .item(Int32.self))
                    }
                }
                out["\(label) k\(bits) coded!=raw"] = coded
                out["\(label) k\(bits) coded!=mlx_gemv_row"] = mlx
                out["\(label) k\(bits) bytes_permille"] = code.byteCount * 1000 / w.nbytes
            }
        }
        return out
    }
}

// The attention MMA consumes two 8-weight fragments per lane. A full SIMD
// step has 512 sign/mantissa bytes and 192 code bytes, in three aligned planes.
extension Inkling2BytesRows {
    static let exp3Header = """
struct ink2_exp3_fragment {
    uint4 sm;
    uint2 codes;
};

template <bool THREE>
inline uint2 ink2_pre_codes(const device uint* p, uint lane) {
    if constexpr (!THREE) return ((const device uint2*)(p + 128u))[lane];
    const uint a = p[128u + lane];
    const uint b = uint(((const device ushort*)(p + 160u))[lane]);
    return uint2(a & 0xFFFFFFu, (a >> 24) | (b << 8));
}

inline ink2_exp3_fragment ink2_exp3_load(const device uint* p, uint lane) {
    return {((const device uint4*)p)[lane], ink2_pre_codes<true>(p, lane)};
}

inline uint4 ink2_exp3_pairs(uint2 sm, uint codes, uint b2) {
    const uint4 v = uint4(sm.x, sm.x >> 8, sm.y, sm.y >> 8);
    const uint4 c = uint4(codes, codes >> 6, codes >> 12, codes >> 18);
    const uint4 e = ((c & 7u) << 7) | ((c & 56u) << 20);
    return (v & 0x007F007Fu) | ((v & 0x00800080u) << 8) | (e + b2);
}

inline void ink2_exp3_patch(thread uint4& pairs, uint mask, const device uchar* stream, uint pos) {
    while (mask != 0u) {
        // The low bit of 3*j is the parity of j. Avoid a dynamically indexed vector.
        const uint bit = ctz(mask), shift = 7u + ((bit & 1u) << 4);
        const uint keep = ~(255u << shift), put = uint(stream[pos++]) << shift;
        if (bit < 6u) pairs.x = (pairs.x & keep) | put;
        else if (bit < 12u) pairs.y = (pairs.y & keep) | put;
        else if (bit < 18u) pairs.z = (pairs.z & keep) | put;
        else pairs.w = (pairs.w & keep) | put;
        mask &= mask - 1u;
    }
}

inline void ink2_exp3_decode(ink2_exp3_fragment f, uint b2, const device uint* esc,
    uint cursor, thread uint4& p0, thread uint4& p1) {
    const uint2 m = f.codes & (f.codes >> 1) & (f.codes >> 2) & 0x249249u;
    const uint count0 = popcount(m.x), count = count0 + popcount(m.y);
    const uint pos = cursor + simd_prefix_exclusive_sum(count);
    p0 = ink2_exp3_pairs(f.sm.xy, f.codes.x, b2);
    p1 = ink2_exp3_pairs(f.sm.zw, f.codes.y, b2);
    const device uchar* stream = (const device uchar*)esc;
    if (m.x != 0u) ink2_exp3_patch(p0, m.x, stream, pos);
    if (m.y != 0u) ink2_exp3_patch(p1, m.y, stream, pos + count0);
}

inline void ink2_exp3_mma(thread simdgroup_float8x8& a0, thread simdgroup_float8x8& a1,
    ink2_exp3_fragment f, uint b2, const device uint* esc, uint cursor, bfloat4 u, bfloat4 v) {
    uint4 p0, p1;
    ink2_exp3_decode(f, b2, esc, cursor, p0, p1);
    bytes_mma_1pair(a0, p0.x, u.x, v.x); bytes_mma_1pair(a1, p1.x, u.x, v.x);
    bytes_mma_1pair(a0, p0.y, u.y, v.y); bytes_mma_1pair(a1, p1.y, u.y, v.y);
    bytes_mma_1pair(a0, p0.z, u.z, v.z); bytes_mma_1pair(a1, p1.z, u.z, v.z);
    bytes_mma_1pair(a0, p0.w, u.w, v.w); bytes_mma_1pair(a1, p1.w, u.w, v.w);
}
"""

    private static let exp3PackHeader = """
inline uint ink2_exp3_index(const device uint* tileRows, uint tile, uint nsb, uint s, uint lane, uint halfRow) {
    const uint fm = ((lane >> 2) & 4u) + ((lane >> 1) & 3u);
    const uint sub = ((lane >> 2) & 2u) | (lane & 1u);
    return ((tileRows[2u * tile + halfRow] + fm) * nsb + s) * 32u + sub * 8u;
}
"""

    // Each chain owns its K steps and writes one prefix-table count.
    static let exp3PackKernel = MLXFast.metalKernel(
        name: "inkling2_exp3_pack", inputNames: ["w", "tileRows", "prm"],
        outputNames: ["tiled", "counts"], source: """
const uint chain = thread_position_in_grid.x >> 5, lane = thread_index_in_simdgroup;
const uint nsb = prm[1], sk = prm[2], base = prm[3], tile = chain / sk;
if (tile >= prm[0]) return;
uint count = 0u;
for (uint s = chain % sk; s < nsb; s += sk) {
    uint4 sm = uint4(0u);
    uint2 codes = uint2(0u);
    #pragma unroll
    for (uint h = 0; h < 2; ++h) {
        const uint at = ink2_exp3_index(tileRows, tile, nsb, s, lane, h);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            const uint v = uint(w[at + j]), e = (v >> 7) & 255u;
            const uint c = min(e - base, 7u);
            const uint b = (v & 127u) | ((v >> 8) & 128u);
            sm[h * 2u + j / 4u] |= b << ((j & 1u) * 16u + (j & 2u) * 4u);
            codes[h] |= c << (j * 3u);
            count += uint(c == 7u);
        }
    }
    device uint* dst = tiled + (tile * nsb + s) * 176u;
    ((device uint4*)dst)[lane] = sm;
    dst[128u + lane] = codes.x | (codes.y << 24);
    ((device ushort*)(dst + 160u))[lane] = ushort(codes.y >> 8);
}
const uint total = simd_sum(count);
if (lane == 0u) counts[chain] = total;
""", header: header + exp3PackHeader)

    static let exp3EscapeKernel = MLXFast.metalKernel(
        name: "inkling2_exp3_escapes", inputNames: ["w", "tileRows", "prm", "offs"],
        outputNames: ["stream", "starts"], source: """
const uint chain = thread_position_in_grid.x >> 5, lane = thread_index_in_simdgroup;
const uint nsb = prm[1], sk = prm[2], base = prm[3], tile = chain / sk;
if (tile >= prm[0]) return;
uint cursor = offs[chain];
for (uint s = chain % sk; s < nsb; s += sk) {
    // Cache the relative cursor before this step. The hot loop only scans lanes.
    if (lane == 0u) starts[tile * nsb + s] = ushort(cursor - offs[chain]);
    uint mask = 0u;
    #pragma unroll
    for (uint h = 0; h < 2; ++h) {
        const uint at = ink2_exp3_index(tileRows, tile, nsb, s, lane, h);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            const uint e = (uint(w[at + j]) >> 7) & 255u;
            mask |= uint(e < base || e >= base + 7u) << (h * 8u + j);
        }
    }
    const uint count = popcount(mask);
    uint pos = cursor + simd_prefix_exclusive_sum(count);
    cursor += simd_sum(count);
    while (mask != 0u) {
        const uint j = ctz(mask);
        const uint at = ink2_exp3_index(tileRows, tile, nsb, s, lane, j >> 3);
        if (pos < offs[chain + 1u]) stream[pos] = uchar(uint(w[at + (j & 7u)]) >> 7);
        ++pos;
        mask &= mask - 1u;
    }
}
""", header: header + exp3PackHeader)

    static let exp3VerifyKernel = MLXFast.metalKernel(
        name: "inkling2_exp3_verify", inputNames: ["w", "tileRows", "prm", "tiled", "esc", "offs", "starts"],
        outputNames: ["mismatches"], source: """
const uint chain = thread_position_in_grid.x >> 5, lane = thread_index_in_simdgroup;
const uint nsb = prm[1], sk = prm[2], tile = chain / sk;
if (tile >= prm[0]) return;
uint cursor = offs[chain];
const uint end = offs[chain + 1u], b2 = prm[3] * 0x00800080u;
bool bad = false;
for (uint s = chain % sk; s < nsb; s += sk) {
    const auto f = ink2_exp3_load(tiled + (tile * nsb + s) * 176u, lane);
    // Bound the replay even if a packed word is corrupt.
    uint count = 0u;
    for (uint j = 0u; j < 24u; j += 3u) {
        count += uint(((f.codes.x >> j) & 7u) == 7u) + uint(((f.codes.y >> j) & 7u) == 7u);
    }
    const uint stepCount = simd_sum(count);
    if (cursor + stepCount > end || cursor != offs[chain] + uint(starts[tile * nsb + s])) {
        bad = true;
        break;
    }
    uint4 p0, p1;
    ink2_exp3_decode(f, b2, esc, cursor, p0, p1);
    cursor += stepCount;
    // Reconstruct the consumer's coordinates independently of the packer.
    const uint qid = lane / 4u, fm = (qid & 4u) + (lane / 2u) % 4u;
    const uint fn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const uint k0 = s * 32u + (fn / 2u) * 8u;
    const uint i0 = (tileRows[tile * 2u] + fm) * (nsb * 32u) + k0;
    const uint i1 = (tileRows[tile * 2u + 1u] + fm) * (nsb * 32u) + k0;
    if (any(p0 != *((const device uint4*)(w + i0))) || any(p1 != *((const device uint4*)(w + i1)))) {
        bad = true;
    }
}
if (bad || cursor != end) atomic_fetch_add_explicit((device atomic_uint*)mismatches, 1u, memory_order_relaxed);
""", header: header + exp3Header)
}
