// Tile-contiguous 8-row superblock layout for NVFP4 MoE expert weights (layers 0..19).
// Re-packs row-major `[E, N, K/8]` uint32 weights into 8-row TG-contiguous 1,024-byte bursts
// (`[E, N/8, 9, 256]` uint32 for K=2304; `[E, N/8, 1152]` uint32 zero-padding for K=1152)
// so every 64-thread grouped-GEMV threadgroup reads 8 consecutive 128-byte cache lines per K-step.
// Pure lossless uint4 permutation, GPU bit-exact self-verified (mismatches == 0) at load time.
import Foundation
import MLX

final class Inkling2ExpertTileBank: @unchecked Sendable {
    let experts: Int
    let outputs: Int
    let inputs: Int
    let packed: MLXArray   // uint32, exact same byte count as source weight

    init(experts: Int, outputs: Int, inputs: Int, packed: MLXArray) {
        self.experts = experts
        self.outputs = outputs
        self.inputs = inputs
        self.packed = packed
    }
}

enum Inkling2ExpertTilePack {
    /// `DARKBLOOM_INKLING2_NVFP4_TILEW=0` disables 8-row tile-contiguous NVFP4 expert weights (default on).
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_NVFP4_TILEW"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    private static let lock = NSLock()
    nonisolated(unsafe) private static var banks: [ObjectIdentifier: (MLXArray, Inkling2ExpertTileBank?)] = [:]

    static func lookup(_ weight: MLXArray) -> Inkling2ExpertTileBank? {
        guard enabled else { return nil }
        let id = ObjectIdentifier(weight)
        return lock.withLock { banks[id]?.1 }
    }

    static func warm(_ model: Inkling2Model) {
        guard enabled else { return }
        for layer in model.model.layers {
            for bank in [layer.mlp.experts.gateUp, layer.mlp.experts.down] {
                guard let q = bank as? Inkling2QuantizedExpertBank, q.format == .nvfp4
                else { continue }
                let w = q.weight
                let id = ObjectIdentifier(w)
                if lock.withLock({ banks[id] != nil }) { continue }
                let built = encodeAndVerify(w, k: q.inputDimensions)
                lock.withLock {
                    if banks[id] == nil { banks[id] = (w, built) }
                }
            }
            Memory.clearCache()
        }
    }

    // K = 2304 (NSB = 72 = 9 * 8): [E, N/8, 9, 64] uint4 = [E, N/8, 9, 256] uint32.
    private static let pack2304Kernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_tile_pack_2304",
        inputNames: ["src", "prm"],
        outputNames: ["dst"],
        source: """
            const uint E = prm[0], N = prm[1];
            const uint totalTiles = E * (N >> 3);
            const uint tid = thread_index_in_threadgroup;
            const uint tileIdx = threadgroup_position_in_grid.x;
            if (tileIdx >= totalTiles) return;
            const uint tilesPerE = N >> 3;
            const uint e = tileIdx / tilesPerE;
            const uint tile = tileIdx % tilesPerE;
            const uint lr = tid >> 3;
            const uint ks = tid & 7u;
            const uint row = tile * 8u + lr;
            const device uint4* s = ((const device uint4*)src) + (size_t(e) * N + row) * 72u + ks;
            device uint4* d = ((device uint4*)dst) + size_t(tileIdx) * (9u * 64u) + tid;
            #pragma unroll
            for (uint step = 0u; step < 9u; step++) {
                d[step * 64u] = s[step * 8u];
            }
            """)

    private static let verify2304Kernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_tile_verify_2304",
        inputNames: ["dst", "src", "prm"],
        outputNames: ["mismatches"],
        source: """
            const uint E = prm[0], N = prm[1];
            const uint totalTiles = E * (N >> 3);
            const uint tid = thread_index_in_threadgroup;
            const uint tileIdx = threadgroup_position_in_grid.x;
            if (tileIdx >= totalTiles) return;
            const uint tilesPerE = N >> 3;
            const uint e = tileIdx / tilesPerE;
            const uint tile = tileIdx % tilesPerE;
            const uint lr = tid >> 3;
            const uint ks = tid & 7u;
            const uint row = tile * 8u + lr;
            const device uint4* s = ((const device uint4*)src) + (size_t(e) * N + row) * 72u + ks;
            const device uint4* d = ((const device uint4*)dst) + size_t(tileIdx) * (9u * 64u) + tid;
            uint bad = 0u;
            #pragma unroll
            for (uint step = 0u; step < 9u; step++) {
                const uint4 a = d[step * 64u], b = s[step * 8u];
                if (a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w) bad++;
            }
            if (bad != 0u) {
                atomic_fetch_add_explicit((device atomic_uint*)mismatches, bad, memory_order_relaxed);
            }
            """)

    // K = 1152 (NSB = 36 = 4 * 8 + 4): [E, N/8, 288] uint4 = [E, N/8, 1152] uint32 (0 padding).
    private static let pack1152Kernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_tile_pack_1152",
        inputNames: ["src", "prm"],
        outputNames: ["dst"],
        source: """
            const uint E = prm[0], N = prm[1];
            const uint totalTiles = E * (N >> 3);
            const uint tid = thread_index_in_threadgroup;
            const uint tileIdx = threadgroup_position_in_grid.x;
            if (tileIdx >= totalTiles) return;
            const uint tilesPerE = N >> 3;
            const uint e = tileIdx / tilesPerE;
            const uint tile = tileIdx % tilesPerE;
            const uint lr = tid >> 3;
            const uint ks = tid & 7u;
            const uint row = tile * 8u + lr;
            const device uint4* s = ((const device uint4*)src) + (size_t(e) * N + row) * 36u + ks;
            device uint4* d = ((device uint4*)dst) + size_t(tileIdx) * 288u;
            #pragma unroll
            for (uint step = 0u; step < 4u; step++) {
                d[step * 64u + tid] = s[step * 8u];
            }
            if (ks < 4u) {
                d[256u + lr * 4u + ks] = s[32u];
            }
            """)

    private static let verify1152Kernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_tile_verify_1152",
        inputNames: ["dst", "src", "prm"],
        outputNames: ["mismatches"],
        source: """
            const uint E = prm[0], N = prm[1];
            const uint totalTiles = E * (N >> 3);
            const uint tid = thread_index_in_threadgroup;
            const uint tileIdx = threadgroup_position_in_grid.x;
            if (tileIdx >= totalTiles) return;
            const uint tilesPerE = N >> 3;
            const uint e = tileIdx / tilesPerE;
            const uint tile = tileIdx % tilesPerE;
            const uint lr = tid >> 3;
            const uint ks = tid & 7u;
            const uint row = tile * 8u + lr;
            const device uint4* s = ((const device uint4*)src) + (size_t(e) * N + row) * 36u + ks;
            const device uint4* d = ((const device uint4*)dst) + size_t(tileIdx) * 288u;
            uint bad = 0u;
            #pragma unroll
            for (uint step = 0u; step < 4u; step++) {
                const uint4 a = d[step * 64u + tid], b = s[step * 8u];
                if (a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w) bad++;
            }
            if (ks < 4u) {
                const uint4 a = d[256u + lr * 4u + ks], b = s[32u];
                if (a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w) bad++;
            }
            if (bad != 0u) {
                atomic_fetch_add_explicit((device atomic_uint*)mismatches, bad, memory_order_relaxed);
            }
            """)

    static func encodeAndVerify(_ weight: MLXArray, k: Int) -> Inkling2ExpertTileBank? {
        guard weight.ndim == 3, weight.dtype == .uint32 else { return nil }
        let e = weight.dim(0)
        let n = weight.dim(1)
        let wCols = weight.dim(2)
        guard wCols == k / 8, e >= 1, n % 8 == 0 else { return nil }
        let totalTiles = e * (n / 8)
        let prm = MLXArray([UInt32(e), UInt32(n), UInt32(k), 0, 0, 0, 0, 0], [8])
        if k == 2304 {
            let packed = pack2304Kernel(
                [weight, prm],
                grid: (totalTiles * 64, 1, 1), threadGroup: (64, 1, 1),
                outputShapes: [[e, n / 8, 9, 256]], outputDTypes: [.uint32])[0]
            let mm = verify2304Kernel(
                [packed, weight, prm],
                grid: (totalTiles * 64, 1, 1), threadGroup: (64, 1, 1),
                outputShapes: [[1]], outputDTypes: [.uint32], initValue: 0)[0]
            eval(packed, mm)
            guard mm.item(UInt32.self) == 0 else { return nil }
            return Inkling2ExpertTileBank(experts: e, outputs: n, inputs: k, packed: packed)
        } else if k == 1152 {
            let packed = pack1152Kernel(
                [weight, prm],
                grid: (totalTiles * 64, 1, 1), threadGroup: (64, 1, 1),
                outputShapes: [[e, n / 8, 1152]], outputDTypes: [.uint32])[0]
            let mm = verify1152Kernel(
                [packed, weight, prm],
                grid: (totalTiles * 64, 1, 1), threadGroup: (64, 1, 1),
                outputShapes: [[1]], outputDTypes: [.uint32], initValue: 0)[0]
            eval(packed, mm)
            guard mm.item(UInt32.self) == 0 else { return nil }
            return Inkling2ExpertTileBank(experts: e, outputs: n, inputs: k, packed: packed)
        }
        return nil
    }
}
