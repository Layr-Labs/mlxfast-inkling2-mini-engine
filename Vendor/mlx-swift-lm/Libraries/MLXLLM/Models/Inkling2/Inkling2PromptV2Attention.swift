import Foundation
import MLX

enum Inkling2PromptV2Attention {
    private final class Cache: @unchecked Sendable {
        private let lock = NSLock()
        private var kernels: [Inkling2PagedAttention.Variant: MLXFast.MLXFastKernel] = [:]
        private var launches: [Inkling2PagedAttention.LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

        func launch(
            variant: Inkling2PagedAttention.Variant, batch: Int, length: Int, heads: Int,
            grid: (Int, Int, Int), threads: Int
        ) -> MLXFast.MLXFastKernel.Launch {
            let key = Inkling2PagedAttention.LaunchKey(
                pass: .prefill, variant: variant, b: batch, l: length, heads: heads, parts: 0)
            return lock.withLock {
                if let hit = launches[key] { return hit }
                let kernel: MLXFast.MLXFastKernel
                if let hit = kernels[variant] {
                    kernel = hit
                } else {
                    let binding = Inkling2PagedAttention.storageBinding(variant.storageBindings)
                    var inputs: [String] = ["q", "rel", "proj", "sinks", "knew", "vnew"]
                    inputs.append(contentsOf: binding.names)
                    inputs.append(contentsOf: ["tables", "rowinfo", "wfence"])
                    kernel = MLXFast.metalKernel(
                        name: variant.name(pass: .prefill) + "_prompt_v2",
                        inputNames: inputs, outputNames: ["out", "fence"],
                        source: prefillBody.replacingOccurrences(of: "PAGES_DECL", with: binding.declaration),
                        header: Inkling2PagedAttentionMetal.header + prefillHeader)
                    if kernels.count >= 1024 { kernels.removeAll() }
                    kernels[variant] = kernel
                }
                let made = kernel.prepare(
                    template: variant.template(pass: .prefill), grid: grid,
                    threadGroup: (threads, 1, 1),
                    outputShapes: [[batch, length, heads * variant.headDim], [1]],
                    outputDTypes: [variant.dtype, .int32])
                if launches.count >= 4096 { launches.removeAll() }
                launches[key] = made
                return made
            }
        }
    }

    private static let cache = Cache()

    static func launch(
        variant: Inkling2PagedAttention.Variant, batch: Int, length: Int, heads: Int,
        grid: (Int, Int, Int), threads: Int
    ) -> MLXFast.MLXFastKernel.Launch {
        cache.launch(variant: variant, batch: batch, length: length, heads: heads, grid: grid, threads: threads)
    }

    static let prefillHeader = #"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
namespace na {
using namespace metal;
constant constexpr float kLog2e = 1.4426950408889634f;

// 16x16 fragment layout of matmul2d's cooperative tensors (MLX NAXFrag):
// lane holds rows fm, fm + 8 and columns fn .. fn + 3; element i = row (i >> 2) * 8, col i % 4.
inline short2 coord(uint lane) {
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    return short2(fn, fm);
}

// C(16x32) += A(16x16) * B(16x32), B given as two 16x16 fragments (TB: B is supplied transposed).
template <typename CT, typename AT, typename BT, bool TB>
inline void mma(thread vec<CT, 8>& c0, thread vec<CT, 8>& c1, thread const vec<AT, 8>& a,
                thread const vec<BT, 8>& b0, thread const vec<BT, 8>& b1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, TB, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ta = op.template get_left_input_cooperative_tensor<AT, BT, CT>();
    auto tb = op.template get_right_input_cooperative_tensor<AT, BT, CT>();
    auto tc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ta)>, metal::remove_addrspace_t<decltype(tb)>, CT>();
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < 8; i++) { ta[i] = a[i]; tb[i] = b0[i]; tb[8 + i] = b1[i]; tc[i] = c0[i]; tc[8 + i] = c1[i]; }
    op.run(ta, tb, tc);
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < 8; i++) { c0[i] = tc[i]; c1[i] = tc[8 + i]; }
}
}  // namespace na

"""#

    static let prefillBody = #"""
    constexpr int NF = D / 16;          // dim fragments
    constexpr int BK = 32;              // keys per tile
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int L = TM ? q_shape[1] : q_shape[2];
    const int QH = TM ? q_shape[2] : q_shape[1];
    const int KVH = TM ? knew_shape[2] : knew_shape[1];
    PAGES_DECL
    const int NQT = (L + QPT - 1) / QPT;
    const int tg = int(threadgroup_position_in_grid.x);
    const int qt_idx = tg / KVH;
    const int qt = NQT - 1 - qt_idx;
    const int kvh = tg - qt_idx * KVH;
    const int b = threadgroup_position_in_grid.y;
    const int maxp = tables_shape[1];
    const device int32_t* info = rowinfo + b * 8;
    const int qstart = info[0];
    const int base = info[1];
    const int tlen = info[2];
    const int window = info[3];
    const float scale_log2e = as_type<float>(info[4]);
    const int i0 = qt * QPT;
    const int i1 = min(L, i0 + QPT) - 1;
    const int pairs = (i1 - i0 + 1) * GQA;
    if (thread_position_in_grid.x == 0 && thread_position_in_grid.y == 0
        && thread_position_in_grid.z == 0) {
        fence[0] = wfence[0] + 1;
    }
    const int pair0 = (int)sg * 16;
    if (pair0 >= pairs) return;
    const short2 fc = na::coord(lane);
    // This lane's two rows (fm, fm + 8).
    int qpos[2], lo[2], hrow[2], irow[2];
    bool present[2];
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 2; r++) {
        const int pair = pair0 + fc.y + r * 8;
        present[r] = pair < pairs;
        irow[r] = i0 + pair / GQA;
        hrow[r] = kvh * GQA + pair % GQA;
        qpos[r] = present[r] ? qstart + irow[r] : -1;
        lo[r] = present[r] ? ink2::lowest_key(qpos[r], base, window) : 0x7fffffff;
    }
    // Block range: the union of the rows' key ranges.
    const int last_pair = min(pair0 + 15, pairs - 1);
    const int qfirst = qstart + i0 + pair0 / GQA;
    const int qlast = qstart + i0 + last_pair / GQA;
    const int kmin = ink2::lowest_key(qfirst, base, window);
    // Keys every present row attends: tiles inside need no masking.
    const int kall_lo = ink2::lowest_key(qlast, base, window);
    const int kall_hi = qfirst;
    // Queries (bf16) hoisted once into registers before the k0 tile loop.
    vec<T, 8> qf[NF];
    _Pragma("clang loop unroll(full)")
    for (int c = 0; c < NF; c++) {
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < 2; r++) {
            const device T* qr = present[r]
                ? q + (size_t)ink2::io_row<TM>(b, hrow[r], irow[r], QH, L) * D : nullptr;
            const vec<T, 4> x = qr ? *reinterpret_cast<const device vec<T, 4>*>(qr + c * 16 + fc.x) : vec<T, 4>(0);
            _Pragma("clang loop unroll(full)")
            for (int e = 0; e < 4; e++) qf[c][r * 4 + e] = x[e];
        }
    }
    vec<T, 8> rf;
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 2; r++) {
        const uint row = present[r] ? ink2::io_row<TM>(b, hrow[r], irow[r], QH, L) : 0u;
        _Pragma("clang loop unroll(full)")
        for (int e = 0; e < 4; e++) {
            const int t = fc.x + e;
            rf[r * 4 + e] = (BIAS == 1 && present[r] && t < DREL) ? rel[(size_t)row * DREL + t] : T(0);
        }
    }
    vec<float, 8> o[NF];
    _Pragma("clang loop unroll(full)")
    for (int c = 0; c < NF; c++) o[c] = 0.0f;
    float m[2] = {-FLT_MAX, -FLT_MAX};
    float l[2] = {0.0f, 0.0f};
    constexpr int SCOLS = (GQA >= 2 && REL % 4 == 0) ? 48 : 64;
    threadgroup float scratch_all[NS * 16 * SCOLS];
    threadgroup float* scratch = scratch_all + sg * 16 * SCOLS;
    const device int32_t* table = tables + (size_t)b * maxp;
    const size_t head = (size_t)kvh * S * D;
    const int dense_stride = TM ? KVH * D : D;
    const size_t ds8 = (size_t)8 * dense_stride;
    const device T* kn = knew + (size_t)ink2::io_row<TM>(b, kvh, 0, KVH, L) * D;
    const device T* vn = vnew + (size_t)ink2::io_row<TM>(b, kvh, 0, KVH, L) * D;
    for (int k0 = (kmin / BK) * BK; k0 <= qlast; k0 += BK) {
        const bool interior = k0 >= kall_lo && k0 >= base && k0 + BK - 1 <= kall_hi;
        const bool dense_tile = (k0 >= qstart) && (k0 >= kmin) && (k0 + BK - 1 < qstart + L);
        const bool pages_tile = !dense_tile && (k0 >= kmin) && (k0 + BK - 1 < qstart);
        int ea = 0;
        int eb = 0;
        // S = Q K^T over 32 keys (compute K pointers only; defer V pointers until P V).
        vec<float, 8> s0 = 0.0f, s1 = 0.0f;
        if (dense_tile) {
            const device T* kp0 = kn + (size_t)(k0 + fc.y - qstart) * dense_stride;
            const device T* kp1 = kp0 + ds8;
            const device T* kp2 = kp1 + ds8;
            const device T* kp3 = kp2 + ds8;
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < NF; c++) {
                const int off = c * 16 + fc.x;
                const vec<T, 4> x0 = *reinterpret_cast<const device vec<T, 4>*>(kp0 + off);
                const vec<T, 4> x1 = *reinterpret_cast<const device vec<T, 4>*>(kp1 + off);
                const vec<T, 4> y0 = *reinterpret_cast<const device vec<T, 4>*>(kp2 + off);
                const vec<T, 4> y1 = *reinterpret_cast<const device vec<T, 4>*>(kp3 + off);
                vec<T, 8> ka, kb;
                _Pragma("clang loop unroll(full)")
                for (int e = 0; e < 4; e++) {
                    ka[e] = x0[e];
                    ka[4 + e] = x1[e];
                    kb[e] = y0[e];
                    kb[4 + e] = y1[e];
                }
                na::mma<float, T, T, true>(s0, s1, qf[c], ka, kb);
            }
        } else if (pages_tile) {
            ea = table[(k0 / S) % tlen];
            eb = table[(k0 / S + 1) % tlen];
            const device T* kp0 = pages.key_page(ea) + head + fc.y * D;
            const device T* kp1 = kp0 + 8 * D;
            const device T* kp2 = pages.key_page(eb) + head + fc.y * D;
            const device T* kp3 = kp2 + 8 * D;
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < NF; c++) {
                const int off = c * 16 + fc.x;
                const vec<T, 4> x0 = *reinterpret_cast<const device vec<T, 4>*>(kp0 + off);
                const vec<T, 4> x1 = *reinterpret_cast<const device vec<T, 4>*>(kp1 + off);
                const vec<T, 4> y0 = *reinterpret_cast<const device vec<T, 4>*>(kp2 + off);
                const vec<T, 4> y1 = *reinterpret_cast<const device vec<T, 4>*>(kp3 + off);
                vec<T, 8> ka, kb;
                _Pragma("clang loop unroll(full)")
                for (int e = 0; e < 4; e++) {
                    ka[e] = x0[e];
                    ka[4 + e] = x1[e];
                    kb[e] = y0[e];
                    kb[4 + e] = y1[e];
                }
                na::mma<float, T, T, true>(s0, s1, qf[c], ka, kb);
            }
        } else {
            const device T* kp[4];
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; j++) {
                const int pos = k0 + fc.y + j * 8;
                kp[j] = nullptr;
                if (pos >= kmin && pos < qstart + L) {
                    if (pos >= qstart) {
                        kp[j] = kn + (size_t)(pos - qstart) * dense_stride;
                    } else {
                        const int entry = table[(pos / S) % tlen];
                        kp[j] = pages.key_page(entry) + head + (pos % S) * D;
                    }
                }
            }
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < NF; c++) {
                vec<T, 8> ka, kb;
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < 2; r++) {
                    const vec<T, 4> x = kp[r] ? *reinterpret_cast<const device vec<T, 4>*>(kp[r] + c * 16 + fc.x) : vec<T, 4>(0);
                    const vec<T, 4> y = kp[2 + r] ? *reinterpret_cast<const device vec<T, 4>*>(kp[2 + r] + c * 16 + fc.x) : vec<T, 4>(0);
                    _Pragma("clang loop unroll(full)")
                    for (int e = 0; e < 4; e++) { ka[r * 4 + e] = x[e]; kb[r * 4 + e] = y[e]; }
                }
                na::mma<float, T, T, true>(s0, s1, qf[c], ka, kb);
            }
        }
        // Scores in log2 units, in place.
        s0 *= scale_log2e;
        s1 *= scale_log2e;
        // Relative bias for distances dbase .. dbase + SCOLS - 1.
        // Reuse a0/a1 across both halves and flush immediately via float4 stores (-16 regs).
        const int dbase_raw = qfirst - (k0 + BK - 1);
        const int dbase = (GQA >= 2 && REL % 4 == 0) ? (dbase_raw & ~3) : dbase_raw;
        const int dspan = qlast - k0 - dbase;
        if (BIAS == 1 && dbase < REL) {
            const bool need_h0 = (dbase + 32 > 0);
            const bool need_h1 = (dspan >= 32) && (dbase + 32 < REL);
            const bool need_a3 = (SCOLS == 64) && (dspan >= 48) && (dbase + 48 < REL);
            if (need_h0) {
                vec<float, 8> a0 = 0.0f, a1 = 0.0f;
                vec<T, 8> p0, p1;
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < 2; r++) {
                    const int t = fc.y + r * 8;
                    const int d0 = dbase + fc.x;
                    const int d1 = d0 + 16;
                    if constexpr (SCOLS == 48) {
                        const vec<T, 4> v0 = (t < DREL && d0 >= 0 && d0 < REL)
                            ? *reinterpret_cast<const device vec<T, 4>*>(proj + t * REL + d0)
                            : vec<T, 4>(0);
                        const vec<T, 4> v1 = (t < DREL && d1 >= 0 && d1 < REL)
                            ? *reinterpret_cast<const device vec<T, 4>*>(proj + t * REL + d1)
                            : vec<T, 4>(0);
                        _Pragma("clang loop unroll(full)")
                        for (int e = 0; e < 4; e++) { p0[r * 4 + e] = v0[e]; p1[r * 4 + e] = v1[e]; }
                    } else {
                        if (t < DREL && d0 >= 0 && d0 + 3 < REL && ((d0 & 3) == 0)) {
                            const vec<T, 4> v0 = *(const device vec<T, 4>*)(proj + t * REL + d0);
                            _Pragma("clang loop unroll(full)")
                            for (int e = 0; e < 4; e++) p0[r * 4 + e] = v0[e];
                        } else {
                            _Pragma("clang loop unroll(full)")
                            for (int e = 0; e < 4; e++) p0[r * 4 + e] = (t < DREL && d0 + e >= 0 && d0 + e < REL) ? proj[t * REL + d0 + e] : T(0);
                        }
                        if (t < DREL && d1 >= 0 && d1 + 3 < REL && ((d1 & 3) == 0)) {
                            const vec<T, 4> v1 = *(const device vec<T, 4>*)(proj + t * REL + d1);
                            _Pragma("clang loop unroll(full)")
                            for (int e = 0; e < 4; e++) p1[r * 4 + e] = v1[e];
                        } else {
                            _Pragma("clang loop unroll(full)")
                            for (int e = 0; e < 4; e++) p1[r * 4 + e] = (t < DREL && d1 + e >= 0 && d1 + e < REL) ? proj[t * REL + d1 + e] : T(0);
                        }
                    }
                }
                na::mma<float, T, T, false>(a0, a1, rf, p0, p1);
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < 2; r++) {
                    const int row = fc.y + r * 8;
                    *reinterpret_cast<threadgroup float4*>(scratch + row * SCOLS + fc.x) =
                        float4(a0[r * 4 + 0], a0[r * 4 + 1], a0[r * 4 + 2], a0[r * 4 + 3]);
                    *reinterpret_cast<threadgroup float4*>(scratch + row * SCOLS + 16 + fc.x) =
                        float4(a1[r * 4 + 0], a1[r * 4 + 1], a1[r * 4 + 2], a1[r * 4 + 3]);
                }
            }
            if (need_h1) {
                vec<float, 8> a0 = 0.0f, a1 = 0.0f;
                vec<T, 8> p0, p1;
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < 2; r++) {
                    const int t = fc.y + r * 8;
                    const int d0 = dbase + 32 + fc.x;
                    const int d1 = d0 + 16;
                    if constexpr (SCOLS == 48) {
                        const vec<T, 4> v0 = (t < DREL && d0 >= 0 && d0 < REL)
                            ? *reinterpret_cast<const device vec<T, 4>*>(proj + t * REL + d0)
                            : vec<T, 4>(0);
                        _Pragma("clang loop unroll(full)")
                        for (int e = 0; e < 4; e++) { p0[r * 4 + e] = v0[e]; p1[r * 4 + e] = T(0); }
                    } else {
                        if (t < DREL && d0 >= 0 && d0 + 3 < REL && ((d0 & 3) == 0)) {
                            const vec<T, 4> v0 = *(const device vec<T, 4>*)(proj + t * REL + d0);
                            _Pragma("clang loop unroll(full)")
                            for (int e = 0; e < 4; e++) p0[r * 4 + e] = v0[e];
                        } else {
                            _Pragma("clang loop unroll(full)")
                            for (int e = 0; e < 4; e++) p0[r * 4 + e] = (t < DREL && d0 + e >= 0 && d0 + e < REL) ? proj[t * REL + d0 + e] : T(0);
                        }
                        if (need_a3) {
                            if (t < DREL && d1 >= 0 && d1 + 3 < REL && ((d1 & 3) == 0)) {
                                const vec<T, 4> v1 = *(const device vec<T, 4>*)(proj + t * REL + d1);
                                _Pragma("clang loop unroll(full)")
                                for (int e = 0; e < 4; e++) p1[r * 4 + e] = v1[e];
                            } else {
                                _Pragma("clang loop unroll(full)")
                                for (int e = 0; e < 4; e++) p1[r * 4 + e] = (t < DREL && d1 + e >= 0 && d1 + e < REL) ? proj[t * REL + d1 + e] : T(0);
                            }
                        } else {
                            _Pragma("clang loop unroll(full)")
                            for (int e = 0; e < 4; e++) p1[r * 4 + e] = T(0);
                        }
                    }
                }
                na::mma<float, T, T, false>(a0, a1, rf, p0, p1);
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < 2; r++) {
                    const int row = fc.y + r * 8;
                    *reinterpret_cast<threadgroup float4*>(scratch + row * SCOLS + 32 + fc.x) =
                        float4(a0[r * 4 + 0], a0[r * 4 + 1], a0[r * 4 + 2], a0[r * 4 + 3]);
                    if constexpr (SCOLS == 64) {
                        if (need_a3) {
                            *reinterpret_cast<threadgroup float4*>(scratch + row * SCOLS + 48 + fc.x) =
                                float4(a1[r * 4 + 0], a1[r * 4 + 1], a1[r * 4 + 2], a1[r * 4 + 3]);
                        }
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 2; r++) {
                const threadgroup float* srow = scratch + (fc.y + r * 8) * SCOLS;
                _Pragma("clang loop unroll(full)")
                for (int e = 0; e < 4; e++) {
                    const int dA = qpos[r] - (k0 + fc.x + e);
                    const int dB = dA - 16;
                    if (dA >= 0 && dA < REL) s0[r * 4 + e] += srow[clamp(dA - dbase, 0, SCOLS - 1)] * na::kLog2e;
                    if (dB >= 0 && dB < REL) s1[r * 4 + e] += srow[clamp(dB - dbase, 0, SCOLS - 1)] * na::kLog2e;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (!interior) {
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 2; r++) {
                _Pragma("clang loop unroll(full)")
                for (int e = 0; e < 4; e++) {
                    const int kA = k0 + fc.x + e;
                    const int kB = kA + 16;
                    const bool okA = present[r] && kA >= lo[r] && kA <= qpos[r];
                    const bool okB = present[r] && kB >= lo[r] && kB <= qpos[r];
                    s0[r * 4 + e] = okA ? s0[r * 4 + e] : -INFINITY;
                    s1[r * 4 + e] = okB ? s1[r * 4 + e] : -INFINITY;
                }
            }
        }
        float corr[2];
        vec<float, 8> p0, p1;
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < 2; r++) {
            float tmax = max(max(max(s0[r * 4], s0[r * 4 + 1]), max(s0[r * 4 + 2], s0[r * 4 + 3])),
                             max(max(s1[r * 4], s1[r * 4 + 1]), max(s1[r * 4 + 2], s1[r * 4 + 3])));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(8)));
            const float mn = max(m[r], tmax);
            corr[r] = fast::exp2(m[r] - mn);
            float ps = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int e = 0; e < 4; e++) {
                p0[r * 4 + e] = fast::exp2(s0[r * 4 + e] - mn);
                p1[r * 4 + e] = fast::exp2(s1[r * 4 + e] - mn);
            }
            _Pragma("clang loop unroll(full)")
            for (int e = 0; e < 4; e++) ps += p0[r * 4 + e];
            _Pragma("clang loop unroll(full)")
            for (int e = 0; e < 4; e++) ps += p1[r * 4 + e];
            ps += simd_shuffle_xor(ps, ushort(1));
            ps += simd_shuffle_xor(ps, ushort(8));
            l[r] = fma(l[r], corr[r], ps);
            m[r] = mn;
        }
        if (corr[0] != 1.0f || corr[1] != 1.0f) {
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < NF; c++) {
                if (corr[0] != 1.0f) {
                    _Pragma("clang loop unroll(full)")
                    for (int e = 0; e < 4; e++) o[c][e] *= corr[0];
                }
                if (corr[1] != 1.0f) {
                    _Pragma("clang loop unroll(full)")
                    for (int e = 0; e < 4; e++) o[c][4 + e] *= corr[1];
                }
            }
        }
        // O += P V: keys 0..15 (p0) and 16..31 (p1), dims in pairs of fragments.
        if (dense_tile) {
            const device T* vp0 = vn + (size_t)(k0 + fc.y - qstart) * dense_stride;
            const device T* vp1 = vp0 + ds8;
            const device T* vp2 = vp1 + ds8;
            const device T* vp3 = vp2 + ds8;
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < NF; c += 2) {
                const int off0 = c * 16 + fc.x;
                const int off1 = off0 + 16;
                {
                    const vec<T, 4> x0 = *reinterpret_cast<const device vec<T, 4>*>(vp0 + off0);
                    const vec<T, 4> y0 = *reinterpret_cast<const device vec<T, 4>*>(vp0 + off1);
                    const vec<T, 4> x1 = *reinterpret_cast<const device vec<T, 4>*>(vp1 + off0);
                    const vec<T, 4> y1 = *reinterpret_cast<const device vec<T, 4>*>(vp1 + off1);
                    vec<T, 8> va, vb;
                    _Pragma("clang loop unroll(full)")
                    for (int e = 0; e < 4; e++) {
                        va[e] = x0[e]; va[4 + e] = x1[e];
                        vb[e] = y0[e]; vb[4 + e] = y1[e];
                    }
                    na::mma<float, float, T, false>(o[c], o[c + 1], p0, va, vb);
                }
                {
                    const vec<T, 4> x0 = *reinterpret_cast<const device vec<T, 4>*>(vp2 + off0);
                    const vec<T, 4> y0 = *reinterpret_cast<const device vec<T, 4>*>(vp2 + off1);
                    const vec<T, 4> x1 = *reinterpret_cast<const device vec<T, 4>*>(vp3 + off0);
                    const vec<T, 4> y1 = *reinterpret_cast<const device vec<T, 4>*>(vp3 + off1);
                    vec<T, 8> va, vb;
                    _Pragma("clang loop unroll(full)")
                    for (int e = 0; e < 4; e++) {
                        va[e] = x0[e]; va[4 + e] = x1[e];
                        vb[e] = y0[e]; vb[4 + e] = y1[e];
                    }
                    na::mma<float, float, T, false>(o[c], o[c + 1], p1, va, vb);
                }
            }
        } else if (pages_tile) {
            const device T* vp0 = pages.value_page(ea) + head + fc.y * D;
            const device T* vp1 = vp0 + 8 * D;
            const device T* vp2 = pages.value_page(eb) + head + fc.y * D;
            const device T* vp3 = vp2 + 8 * D;
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < NF; c += 2) {
                const int off0 = c * 16 + fc.x;
                const int off1 = off0 + 16;
                {
                    const vec<T, 4> x0 = *reinterpret_cast<const device vec<T, 4>*>(vp0 + off0);
                    const vec<T, 4> y0 = *reinterpret_cast<const device vec<T, 4>*>(vp0 + off1);
                    const vec<T, 4> x1 = *reinterpret_cast<const device vec<T, 4>*>(vp1 + off0);
                    const vec<T, 4> y1 = *reinterpret_cast<const device vec<T, 4>*>(vp1 + off1);
                    vec<T, 8> va, vb;
                    _Pragma("clang loop unroll(full)")
                    for (int e = 0; e < 4; e++) {
                        va[e] = x0[e]; va[4 + e] = x1[e];
                        vb[e] = y0[e]; vb[4 + e] = y1[e];
                    }
                    na::mma<float, float, T, false>(o[c], o[c + 1], p0, va, vb);
                }
                {
                    const vec<T, 4> x0 = *reinterpret_cast<const device vec<T, 4>*>(vp2 + off0);
                    const vec<T, 4> y0 = *reinterpret_cast<const device vec<T, 4>*>(vp2 + off1);
                    const vec<T, 4> x1 = *reinterpret_cast<const device vec<T, 4>*>(vp3 + off0);
                    const vec<T, 4> y1 = *reinterpret_cast<const device vec<T, 4>*>(vp3 + off1);
                    vec<T, 8> va, vb;
                    _Pragma("clang loop unroll(full)")
                    for (int e = 0; e < 4; e++) {
                        va[e] = x0[e]; va[4 + e] = x1[e];
                        vb[e] = y0[e]; vb[4 + e] = y1[e];
                    }
                    na::mma<float, float, T, false>(o[c], o[c + 1], p1, va, vb);
                }
            }
        } else {
            const device T* vp[4];
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; j++) {
                const int pos = k0 + fc.y + j * 8;
                vp[j] = nullptr;
                if (pos >= kmin && pos < qstart + L) {
                    if (pos >= qstart) {
                        vp[j] = vn + (size_t)(pos - qstart) * dense_stride;
                    } else {
                        const int entry = table[(pos / S) % tlen];
                        vp[j] = pages.value_page(entry) + head + (pos % S) * D;
                    }
                }
            }
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < NF; c += 2) {
                _Pragma("clang loop unroll(full)")
                for (int kh = 0; kh < 2; kh++) {
                    vec<T, 8> va, vb;
                    _Pragma("clang loop unroll(full)")
                    for (int r = 0; r < 2; r++) {
                        const device T* src = vp[kh * 2 + r];
                        const vec<T, 4> x = src ? *reinterpret_cast<const device vec<T, 4>*>(src + c * 16 + fc.x) : vec<T, 4>(0);
                        const vec<T, 4> y = src ? *reinterpret_cast<const device vec<T, 4>*>(src + (c + 1) * 16 + fc.x) : vec<T, 4>(0);
                        _Pragma("clang loop unroll(full)")
                        for (int e = 0; e < 4; e++) { va[r * 4 + e] = x[e]; vb[r * 4 + e] = y[e]; }
                    }
                    na::mma<float, float, T, false>(o[c], o[c + 1], kh == 0 ? p0 : p1, va, vb);
                }
            }
        }
    }
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 2; r++) {
        if (!present[r]) continue;
        const float2 f = ink2::sink_factors(m[r], l[r], float(sinks[ink2::io_row<TM>(b, hrow[r], irow[r], QH, L)]));
        device T* orow = out + ((size_t)(b * L + irow[r]) * QH + hrow[r]) * D;
        _Pragma("clang loop unroll(full)")
        for (int c = 0; c < NF; c++) {
            *reinterpret_cast<device vec<T, 4>*>(orow + c * 16 + fc.x) = vec<T, 4>(
                T(ink2::finish_value(o[c][r * 4 + 0], f)),
                T(ink2::finish_value(o[c][r * 4 + 1], f)),
                T(ink2::finish_value(o[c][r * 4 + 2], f)),
                T(ink2::finish_value(o[c][r * 4 + 3], f)));
        }
    }
"""#

}
