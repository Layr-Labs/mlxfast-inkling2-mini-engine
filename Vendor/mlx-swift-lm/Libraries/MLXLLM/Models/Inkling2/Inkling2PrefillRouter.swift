import Foundation
import MLX

/// An exact FP32 router fold with short BF16 operand panels. The prepacked
/// weight is just a transposition of the checkpoint values; each lane folds
/// the same k-ascending `fma` chain as `Inkling2ExactFP32`.
enum Inkling2PrefillRouter {
    private final class Cache: @unchecked Sendable {
        let lock = NSLock()
        var weights: [ObjectIdentifier: (MLXArray, MLXArray)] = [:]
        var launches: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

        func packed(_ weight: MLXArray, prepare: Bool) -> MLXArray? {
            let id = ObjectIdentifier(weight)
            if let hit = lock.withLock({ weights[id] }) { return hit.1 }
            if !prepare { return nil }
            guard weight.dtype == .bfloat16 || weight.dtype == .float32,
                (try? weight.evaluatedBufferInfo()) != nil
            else { return nil }
            let exact = weight.asType(.bfloat16)
            if weight.dtype == .float32, !arrayEqual(exact.asType(.float32), weight).item(Bool.self) {
                return nil
            }
            let p = contiguous(exact.transposed())
            eval(p)
            return lock.withLock {
                if weights.count >= 256 { weights.removeAll(keepingCapacity: true) }
                weights[id] = (weight, p)
                return p
            }
        }
    }

    private struct LaunchKey: Hashable {
        let rows, hidden, outputs: Int
        let tile: Tile
        let topK: Int
    }

    struct Tile: Hashable {
        let m, n, k: Int
        var tx: Int { n / 2 }
        var ty: Int { 256 / tx }
    }
    private static let cache = Cache()

    static func prepare(_ weight: MLXArray) {
        guard weight.ndim == 2, weight.dim(0) >= 64, weight.dim(0) % 64 == 0,
            weight.dim(1) > 0, weight.dim(1) % 64 == 0
        else { return }
        _ = cache.packed(weight, prepare: true)
    }

    static func invalidate(_ weight: MLXArray) {
        _ = cache.lock.withLock { cache.weights.removeValue(forKey: ObjectIdentifier(weight)) }
    }

    static func logits(_ x: MLXArray, weight: MLXArray, tile: Tile = Tile(m: 32, n: 64, k: 32)) -> MLXArray? {
        product(x, weight: weight, tile: tile)?.first
    }

    static func route(_ x: MLXArray, router: Inkling2Router,
        tile: Tile = Tile(m: 16, n: 128, k: 32)) -> (MLXArray, MLXArray)? {
        guard router.weight.dim(0) == 128, router.topK == 8, router.bias.dtype == .float32,
            tile.n == 128, tile.m * tile.n <= tile.k * (tile.n + 4),
            let result = product(x, weight: router.weight, tile: tile, bias: router.bias,
                params: Inkling2Kernels.routerParameters(router.routeScale))
        else { return nil }
        return (result[0], result[1])
    }

    private static func product(_ x: MLXArray, weight: MLXArray, tile: Tile,
        bias: MLXArray? = nil, params: MLXArray? = nil) -> [MLXArray]? {
        guard !Inkling2RowExact.active, Inkling2ExactFP32.active, Inkling2ExactFP32.tilesActive,
            Inkling2ExactFP32.environmentTile == nil, Inkling2ExactFP32.tileOverride == nil,
            x.ndim == 2, x.dtype == .bfloat16, x.dim(0) >= 64,
            let w = cache.packed(weight, prepare: false), x.dim(1) == w.dim(0)
        else { return nil }
        let (m, k, n) = (x.dim(0), w.dim(0), w.dim(1))
        guard n % tile.n == 0, k % tile.k == 0, tile.m % tile.ty == 0,
            4 * tile.k * (tile.m + tile.n + 5) <= 32768,
            tile.k * tile.n % 1024 == 0, tile.k * tile.m % 4 == 0
        else { return nil }
        let fused = bias != nil
        let key = LaunchKey(rows: m, hidden: k, outputs: n, tile: tile, topK: fused ? 8 : 0)
        let launch = cache.lock.withLock {
            if let hit = cache.launches[key] { return hit }
            if cache.launches.count >= 256 { cache.launches.removeAll(keepingCapacity: true) }
            let new = (fused ? fusedKernel : kernel).prepare(
                template: [("K", k), ("N", n), ("BM", tile.m), ("BN", tile.n), ("BK", tile.k)],
                grid: (n / tile.n * tile.tx, ((m + tile.m - 1) / tile.m) * tile.ty, 1),
                threadGroup: (tile.tx, tile.ty, 1),
                outputShapes: fused ? [[m, 8], [m, 8]] : [[m, n]],
                outputDTypes: fused ? [.uint32, .float32] : [.float32])
            cache.launches[key] = new
            return new
        }
        if let bias, let params { return launch([x, w, bias, params]) }
        return launch([x, w])
    }

    private static let panelSource = """
        constexpr int TX = BN / 2, TY = 256 / TX, RM = BM / TY;
        constexpr int RX = (BM * BK + 1023) / 1024, RW = BN * BK / 1024;
        threadgroup bfloat xs[2][BK][BM+1];
        threadgroup bfloat ws[2][BK][BN+4];
        const int tx = int(thread_position_in_threadgroup.x), ty = int(thread_position_in_threadgroup.y);
        const int tid = ty * TX + tx, m0 = int(threadgroup_position_in_grid.y) * BM;
        const int n0 = int(threadgroup_position_in_grid.x) * BN, rows = x_shape[0];
        const int w0 = tid * 4;
        const int wr = w0 / BN, wn = w0 % BN;
        const device bfloat* wp = w + size_t(wr) * N + n0 + wn;
        const device bfloat* xp[RX];
        #pragma unroll
        for (int i = 0; i < RX; i++) {
            const int e = (tid + 256 * i) * 4, r = e / BK, kk = e % BK;
            if (r < BM) {
                xp[i] = x + size_t(min(m0 + r, rows - 1)) * K + kk;
                const bfloat4 t = *(const device bfloat4*)xp[i];
                xs[0][kk + 0][r] = t.x; xs[0][kk + 1][r] = t.y;
                xs[0][kk + 2][r] = t.z; xs[0][kk + 3][r] = t.w;
            }
        }
        #pragma unroll
        for (int i = 0; i < RW; i++) {
            *(threadgroup bfloat4*)(&ws[0][wr + (1024 / BN)*i][wn])
                = *(const device bfloat4*)(wp + size_t((1024 / BN)*i) * N);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float a[RM][2];
        #pragma unroll
        for (int i = 0; i < RM; i++) { a[i][0] = 0; a[i][1] = 0; }
        for (int kb = 0; kb < K / BK; kb++) {
            const int cur = kb & 1, next = cur ^ 1;
            const bool more = kb + 1 < K / BK;
            bfloat4 wx[RW], xx[RX];
            if (more) {
                wp += size_t(BK) * N;
                #pragma unroll
                for (int i = 0; i < RX; i++) if ((tid + 256 * i) * 4 < BM * BK) {
                    xp[i] += BK; xx[i] = *(const device bfloat4*)xp[i];
                }
                #pragma unroll
                for (int i = 0; i < RW; i++) wx[i] = *(const device bfloat4*)(wp + size_t((1024 / BN)*i) * N);
            }
            #pragma clang loop unroll_count(4)
            for (int k = 0; k < BK; k++) {
                const float w0k = float(ws[cur][k][tx]), w1k = float(ws[cur][k][tx + TX]);
                #pragma unroll
                for (int r = 0; r < RM; r++) {
                    const float xk = float(xs[cur][k][ty + r * TY]);
                    a[r][0] = fma(xk, w0k, a[r][0]); a[r][1] = fma(xk, w1k, a[r][1]);
                }
            }
            if (more) {
                #pragma unroll
                for (int i = 0; i < RX; i++) {
                    const int e = (tid + 256 * i) * 4, r = e / BK, kk = e % BK;
                    if (r < BM) {
                        const bfloat4 t = xx[i];
                        xs[next][kk + 0][r] = t.x; xs[next][kk + 1][r] = t.y;
                        xs[next][kk + 2][r] = t.z; xs[next][kk + 3][r] = t.w;
                    }
                }
                #pragma unroll
                for (int i = 0; i < RW; i++) *(threadgroup bfloat4*)(&ws[next][wr + (1024 / BN)*i][wn]) = wx[i];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        """

    private static let kernel = MLXFast.metalKernel(
        name: "inkling2_prefill_router_bf16_panels", inputNames: ["x", "w"], outputNames: ["y"],
        source: panelSource + """
        const int m = m0 + ty, n = n0 + tx;
        #pragma unroll
        for (int r = 0; r < RM; r++) {
            const int row = m + r * TY;
            if (row < rows) { y[size_t(row)*N + n] = a[r][0]; y[size_t(row)*N + n+TX] = a[r][1]; }
        }
        """)

    private static let fusedKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_router_bf16_select", inputNames: ["x", "w", "bias", "params"],
        outputNames: ["indices", "weights"], source: panelSource + """
        // Reuse the no-longer-live staged weight panels for the completed logits.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* logits = reinterpret_cast<threadgroup float*>(ws);
        #pragma unroll
        for (int r = 0; r < RM; r++) {
            const int row = ty + r * TY;
            logits[row * N + tx] = a[r][0]; logits[row * N + tx + TX] = a[r][1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int lane = int(thread_index_in_simdgroup), sg = int(simdgroup_index_in_threadgroup);
        for (int r = sg; r < BM && m0 + r < rows; r += 8) {
            float score[4], sel[4], picked[8];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const int e = lane + 32 * j;
                const float z = logits[r * N + e];
                const float p = 1.0f / (1.0f + metal::precise::exp(metal::abs(z)));
                score[j] = z < 0.0f ? p : 1.0f - p;
                sel[j] = score[j] + bias[e];
            }
            for (int k = 0; k < 8; k++) {
                float best = -INFINITY;
                int id = 128;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int e = lane + 32 * j;
                    if (sel[j] > best || (sel[j] == best && e < id)) { best = sel[j]; id = e; }
                }
                const float top = simd_max(best);
                const int winner = simd_min(best == top ? id : 128);
                float value = 0;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (lane + 32 * j == winner) { value = score[j]; sel[j] = -INFINITY; }
                }
                picked[k] = simd_sum(value);
                if (lane == 0) indices[(m0+r) * 8 + k] = uint(winner);
            }
            if (lane == 0) {
                float total = 0;
                #pragma unroll
                for (int k = 0; k < 8; k++) total += picked[k];
                total += params[1];
                #pragma unroll
                for (int k = 0; k < 8; k++) weights[(m0+r) * 8 + k] = picked[k] / total * params[0];
            }
        }
        """)
}
