// Gate-tail normalization on load for small row-exact verify windows.
import Foundation
import MLX

extension Inkling2Kernels {
    /// `DARKBLOOM_INKLING2_GATE_TAIL_ROWS=0` keeps scale + product for windows.
    static let gateTailRowsEnabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_GATE_TAIL_ROWS"] != "0"

    // Keep the existing MMA program, replacing only its input accessor. Each
    // weight fragment still serves all window rows in the same MMA tile.
    private static let gateTailRowsHeader: String = {
        var source = header
        func replace(_ old: String, _ new: String, count: Int = 1) {
            precondition(
                source.components(separatedBy: old).count == count + 1,
                "Inkling2 MMA input accessor changed")
            source = source.replacingOccurrences(of: old, with: new)
        }
        replace(
            "typename OPT = float, int PF = 1, typename XR>",
            "typename OPT = float, int PF = 1, typename XR, typename XL>")
        replace(
            "const device T* x, XR xrow, int count, const device WT* row0,",
            "XL xl, XR xrow, int count, const device WT* row0,")
        replace(
            "ink2_load8<T>(x + xo[2 * t] + kx)",
            "xl.load8(int(xo[2 * t]) / K, kx)", count: 2)
        replace(
            "ink2_load8<T>(x + xo[2 * t + 1] + kx)",
            "xl.load8(int(xo[2 * t + 1]) / K, kx)", count: 2)
        return source + stagedLoaderHeader + """

            template <typename T, typename NWT, int K, bool STAGED>
            struct ink2_xl_tail_rows {
                const device float* vals;
                const device NWT* nw;
                const threadgroup float* scales;
                const threadgroup T* xs;
                inline ink2_v8 load8(int row, int k0) const {
                    if constexpr (STAGED) {
                        return ink2_xl_staged<T, 0>{xs + size_t(row) * K}.load8(k0);
                    }
                    const ink2_v8 v = ink2_load8<float>(vals + size_t(row) * K + k0);
                    const ink2_v8 w = ink2_load8<NWT>(nw + k0);
                    const float scale = scales[row];
                    ink2_v8 r;
                    r.lo = float4(
                        float(static_cast<T>(w.lo.x * (v.lo.x * scale))),
                        float(static_cast<T>(w.lo.y * (v.lo.y * scale))),
                        float(static_cast<T>(w.lo.z * (v.lo.z * scale))),
                        float(static_cast<T>(w.lo.w * (v.lo.w * scale))));
                    r.hi = float4(
                        float(static_cast<T>(w.hi.x * (v.hi.x * scale))),
                        float(static_cast<T>(w.hi.y * (v.hi.y * scale))),
                        float(static_cast<T>(w.hi.z * (v.hi.z * scale))),
                        float(static_cast<T>(w.hi.w * (v.hi.w * scale))));
                    return r;
                }
            };
            """
    }()

    private static let gateTailRowsKernel = MLXFast.metalKernel(
        name: "inkling2_segmented_tail_rows",
        inputNames: [
            "vals", "parts", "nw0", "nw1", "nw2", "w0", "w1", "w2", "w3", "w4",
            "w5", "w6", "w7", "prm",
        ],
        outputNames: ["out"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const int ks = int(simdgroup_index_in_threadgroup);
            const int tid = int(thread_index_in_threadgroup);
            const int rows = vals_shape[1];
            int tile = int(threadgroup_position_in_grid.x);
            const int sizes[8] = {N0, N1, N2, N3, N4, N5, N6, N7};
            const int sources[8] = {X0, X1, X2, X3, X4, X5, X6, X7};
            int seg = 0;
            int col = 0;
            for (; seg < NSEG - 1; seg++) {
                const int tiles = (sizes[seg] + 7) / 8;
                if (tile < tiles) {
                    break;
                }
                tile -= tiles;
                col += sizes[seg];
            }
            const int nseg = sizes[seg];
            const int first = tile * 8;
            const int nb = nseg >= 8 ? min(first, nseg - 8) : 0;
            const int valid = min(8, nseg);
            const int plane = sources[seg];
            const device WT* wsel = seg == 0 ? w0 : seg == 1 ? w1 : seg == 2 ? w2 : seg == 3 ? w3
                : seg == 4 ? w4 : seg == 5 ? w5 : seg == 6 ? w6 : w7;
            const device NWT* nw = plane == 0 ? nw0 : plane == 1 ? nw1 : nw2;
            threadgroup float scales[8];
            if (tid < rows) {
                float total = 0.0f;
                for (int s = 0; s < 32; s++) {
                    total += parts[(plane * rows + tid) * 32 + s];
                }
                scales[tid] = metal::precise::rsqrt(total / float(K) + prm[0]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup uint4 xs4[STAGE ? (ROWS * K * sizeof(T) + 15) / 16 : 1];
            threadgroup T* xs = (threadgroup T*)xs4;
            const device float* planeVals = vals + size_t(plane) * rows * K;
            if (STAGE) {
                const ink2_xl_tail_rows<T, NWT, K, false> load{planeVals, nw, scales, xs};
                for (int e = tid * 8; e < rows * K; e += int(threads_per_threadgroup.x) * 8) {
                    const ink2_v8 u = load.load8(e / K, e % K);
                    xs[e] = static_cast<T>(u.lo.x);
                    xs[e + 1] = static_cast<T>(u.lo.y);
                    xs[e + 2] = static_cast<T>(u.lo.z);
                    xs[e + 3] = static_cast<T>(u.lo.w);
                    xs[e + 4] = static_cast<T>(u.hi.x);
                    xs[e + 5] = static_cast<T>(u.hi.y);
                    xs[e + 6] = static_cast<T>(u.hi.z);
                    xs[e + 7] = static_cast<T>(u.hi.w);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            threadgroup float buf[SK * 64];
            threadgroup float* mine = buf + ks * 64;
            const ink2_rows_contiguous src{0};
            const ink2_xl_tail_rows<T, NWT, K, STAGE> input{planeVals, nw, scales, xs};
            ink2_mma_tile<T, WT, 0, K, SK, 1, false, OPT, PF>(
                input, src, rows, wsel + size_t(nb) * K, nullptr, K, 0, lane, ks, mine, valid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = tid; e < 64; e += int(threads_per_threadgroup.x)) {
                const int nl = e % 8;
                const int r = e / 8;
                const int n = nb + nl;
                if (r >= rows || nl >= valid || n < first || n >= nseg) {
                    continue;
                }
                const int at = nl * 8 + r;
                float v = buf[at];
                for (int s = 1; s < SK; s++) {
                    v += buf[s * 64 + at];
                }
                out[size_t(r) * NTOT + col + n] = static_cast<OT>(v);
            }
            """,
        header: gateTailRowsHeader)

    private struct GateTailRowsKey: Hashable {
        let dtype: DType
        let weightType: DType
        let normType: DType
        let outType: DType
        let k: Int
        let rows: Int
        let sizes: [Int]
        let sources: [Int]
        let prefetch: Int
        let staged: Bool
    }

    private final class GateTailRowsLaunches: @unchecked Sendable {
        private let lock = NSLock()
        private var entries: [GateTailRowsKey: MLXFast.MLXFastKernel.Launch] = [:]

        func launch(
            _ key: GateTailRowsKey, _ make: () -> MLXFast.MLXFastKernel.Launch
        ) -> MLXFast.MLXFastKernel.Launch {
            lock.withLock {
                if let hit = entries[key] { return hit }
                let launch = make()
                entries[key] = launch
                return launch
            }
        }
    }

    private static let gateTailRowsLaunches = GateTailRowsLaunches()

    static func gateTailRowsProduct(
        vals: MLXArray, parts: MLXArray, norms: [MLXArray], segments: [Segment],
        k: Int, dtype: DType, outType: DType, params: MLXArray
    ) -> MLXArray? {
        let rows = vals.dim(1)
        guard gateTailRowsEnabled, (2 ... 8).contains(rows), (1 ... 3).contains(norms.count),
            vals.dtype == .float32, parts.dtype == .float32,
            parts.shape == [norms.count, rows, 32], vals.dim(0) == norms.count,
            norms.allSatisfy({ $0.shape == [k] && $0.dtype == norms[0].dtype }),
            norms[0].dtype == dtype || norms[0].dtype == .float32,
            segments.allSatisfy({ (0 ..< norms.count).contains($0.input) })
        else { return nil }
        let wt = segments[0].weight.dtype
        let sizes = segments.map { $0.weight.dim(0) }
        let total = sizes.reduce(0, +)
        let tiles = sizes.reduce(0) { $0 + ($1 + 7) / 8 }
        let sk = segmentedSplitK(k, outputs: total)
        let pf = prefetch(threadgroups: tiles)
        let opt = operandType(x: dtype, weight: wt, dense: true)
        // Keep staged inputs, MMA partials and scales within 32 KiB.
        let stage = stagedInputs && rows * k * dtype.size + sk * 64 * 4 + 32 <= 32 * 1024
        let key = GateTailRowsKey(
            dtype: dtype, weightType: wt, normType: norms[0].dtype, outType: outType,
            k: k, rows: rows, sizes: sizes, sources: segments.map(\.input), prefetch: pf,
            staged: stage)
        let launch = gateTailRowsLaunches.launch(key) {
            var template: [(String, any KernelTemplateArg)] = [
                ("T", dtype), ("WT", wt), ("OT", outType), ("NWT", norms[0].dtype),
                ("K", k), ("SK", sk), ("NSEG", segments.count), ("NTOT", total),
                ("OPT", opt), ("PF", pf), ("ROWS", rows), ("STAGE", stage),
            ]
            for i in 0 ..< 8 {
                template.append(("N\(i)", i < sizes.count ? sizes[i] : 8))
                template.append(("X\(i)", i < segments.count ? segments[i].input : 0))
            }
            return gateTailRowsKernel.prepare(
                template: template, grid: (tiles * 32 * sk, 1, 1), threadGroup: (32 * sk, 1, 1),
                outputShapes: [[rows, total]], outputDTypes: [outType])
        }
        // Typed steps: one concatenated literal is too slow for the type checker.
        var inputs: [MLXArray] = [vals, parts]
        for i in 0 ..< 3 { inputs.append(norms[min(i, norms.count - 1)]) }
        for i in 0 ..< 8 { inputs.append(segments[min(i, segments.count - 1)].weight) }
        inputs.append(params)
        let outputs: [MLXArray] = launch(inputs)
        return outputs[0]
    }
}
