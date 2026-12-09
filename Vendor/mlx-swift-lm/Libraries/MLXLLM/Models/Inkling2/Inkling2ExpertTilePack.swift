// Tile-contiguous 8-row superblock layout for NVFP4 (layers 0..19) and MXFP8 (layers 20..23)
// MoE expert weights. Re-packs row-major `[E, N, WCols]` uint32 weights into 8-row TG-contiguous
// bursts so every 64-thread grouped-GEMV threadgroup reads 8 consecutive 128B cache lines (NVFP4)
// or 16 consecutive 128B cache lines (MXFP8) per K-step with zero padding.
// Pure lossless uint4 permutation, GPU bit-exact self-verified at load time.
import Foundation
import MLX

final class Inkling2ExpertTileBank: @unchecked Sendable {
    let experts: Int
    let outputs: Int
    let inputs: Int
    let format: Inkling2ExpertFormat
    let packed: MLXArray   // uint32, exact same byte count as source weight

    init(experts: Int, outputs: Int, inputs: Int, format: Inkling2ExpertFormat, packed: MLXArray) {
        self.experts = experts
        self.outputs = outputs
        self.inputs = inputs
        self.format = format
        self.packed = packed
    }
}

enum Inkling2ExpertTilePack {
    static let nvfp4EnvSet: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_NVFP4_TILEW"] != nil
    static let mxfp8EnvSet: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MXFP8_TILEW"] != nil

    static let nvfp4Enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_NVFP4_TILEW"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    static let mxfp8Enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MXFP8_TILEW"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    nonisolated(unsafe) static var nvfp4TunedEnabled: Bool? = nil
    nonisolated(unsafe) static var mxfp8TunedEnabled: Bool? = nil

    private static let lock = NSLock()
    nonisolated(unsafe) private static var banks: [ObjectIdentifier: (MLXArray, Inkling2ExpertTileBank?)] = [:]

    static func lookup(_ weight: MLXArray, format: Inkling2ExpertFormat = .nvfp4, ignoreTune: Bool = false) -> Inkling2ExpertTileBank? {
        switch format {
        case .nvfp4:
            if !ignoreTune {
                let on = nvfp4EnvSet ? nvfp4Enabled : (nvfp4TunedEnabled ?? nvfp4Enabled)
                guard on else { return nil }
            } else {
                guard nvfp4Enabled else { return nil }
            }
        case .mxfp8:
            if !ignoreTune {
                let on = mxfp8EnvSet ? mxfp8Enabled : (mxfp8TunedEnabled ?? mxfp8Enabled)
                guard on else { return nil }
            } else {
                guard mxfp8Enabled else { return nil }
            }
        case .dense:
            return nil
        }
        let id = ObjectIdentifier(weight)
        return lock.withLock { banks[id]?.1 }
    }

    @discardableResult
    static func warm(weight w: MLXArray, k: Int, format: Inkling2ExpertFormat) -> Inkling2ExpertTileBank? {
        guard (format == .nvfp4 && nvfp4Enabled) || (format == .mxfp8 && mxfp8Enabled) else { return nil }
        let id = ObjectIdentifier(w)
        if let hit = lock.withLock({ banks[id] }) { return hit.1 }
        let built = encodeAndVerify(w, k: k, format: format)
        lock.withLock { if banks[id] == nil { banks[id] = (w, built) } }
        return built
    }

    static func warm(_ model: Inkling2Model) {
        guard nvfp4Enabled || mxfp8Enabled else { return }
        for layer in model.model.layers {
            for bank in [layer.mlp.experts.gateUp, layer.mlp.experts.down] {
                guard let q = bank as? Inkling2QuantizedExpertBank else { continue }
                if q.format == .nvfp4 && !nvfp4Enabled { continue }
                if q.format == .mxfp8 && !mxfp8Enabled { continue }
                let w = q.weight
                let id = ObjectIdentifier(w)
                if lock.withLock({ banks[id] != nil }) { continue }
                let built = encodeAndVerify(w, k: q.inputDimensions, format: q.format)
                lock.withLock {
                    if banks[id] == nil { banks[id] = (w, built) }
                }
            }
            Memory.clearCache()
        }
    }

    // NVFP4 K = 2304 (NSB = 72 = 9 * 8): [E, N/8, 9, 256] uint32.
    private static let packNVFP4_2304 = MLXFast.metalKernel(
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

    private static let verifyNVFP4_2304 = MLXFast.metalKernel(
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
            const device uint4* d = ((device uint4*)dst) + size_t(tileIdx) * (9u * 64u) + tid;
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

    // NVFP4 K = 1152 (NSB = 36 = 4 * 8 + 4): [E, N/8, 1152] uint32 (0 padding).
    private static let packNVFP4_1152 = MLXFast.metalKernel(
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

    private static let verifyNVFP4_1152 = MLXFast.metalKernel(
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
            const device uint4* d = ((device uint4*)dst) + size_t(tileIdx) * 288u;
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

    // MXFP8 K = 2304 (NSB = 72 = 9 * 8, 2 uint4 per SB): [E, N/8, 9, 512] uint32.
    private static let packMXFP8_2304 = MLXFast.metalKernel(
        name: "inkling2_mxfp8_tile_pack_2304",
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
            const device uint4* s = ((const device uint4*)src) + ((size_t(e) * N + row) * 72u + ks) * 2u;
            device uint4* d = ((device uint4*)dst) + (size_t(tileIdx) * (9u * 64u) + tid) * 2u;
            #pragma unroll
            for (uint step = 0u; step < 9u; step++) {
                d[step * 128u] = s[step * 16u];
                d[step * 128u + 1u] = s[step * 16u + 1u];
            }
            """)

    private static let verifyMXFP8_2304 = MLXFast.metalKernel(
        name: "inkling2_mxfp8_tile_verify_2304",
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
            const device uint4* s = ((const device uint4*)src) + ((size_t(e) * N + row) * 72u + ks) * 2u;
            const device uint4* d = ((device uint4*)dst) + (size_t(tileIdx) * (9u * 64u) + tid) * 2u;
            uint bad = 0u;
            #pragma unroll
            for (uint step = 0u; step < 9u; step++) {
                const uint4 a0 = d[step * 128u], b0 = s[step * 16u];
                const uint4 a1 = d[step * 128u + 1u], b1 = s[step * 16u + 1u];
                if (a0.x != b0.x || a0.y != b0.y || a0.z != b0.z || a0.w != b0.w) bad++;
                if (a1.x != b1.x || a1.y != b1.y || a1.z != b1.z || a1.w != b1.w) bad++;
            }
            if (bad != 0u) {
                atomic_fetch_add_explicit((device atomic_uint*)mismatches, bad, memory_order_relaxed);
            }
            """)

    // MXFP8 K = 1152 (NSB = 36 = 4 * 8 + 4, 2 uint4 per SB): [E, N/8, 2304] uint32 (0 padding).
    private static let packMXFP8_1152 = MLXFast.metalKernel(
        name: "inkling2_mxfp8_tile_pack_1152",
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
            const device uint4* s = ((const device uint4*)src) + ((size_t(e) * N + row) * 36u + ks) * 2u;
            device uint4* d = ((device uint4*)dst) + size_t(tileIdx) * 576u;
            #pragma unroll
            for (uint step = 0u; step < 4u; step++) {
                const uint dstOff = (step * 64u + tid) * 2u;
                d[dstOff] = s[step * 16u];
                d[dstOff + 1u] = s[step * 16u + 1u];
            }
            if (ks < 4u) {
                const uint dstOff = (256u + lr * 4u + ks) * 2u;
                d[dstOff] = s[64u];
                d[dstOff + 1u] = s[65u];
            }
            """)

    private static let verifyMXFP8_1152 = MLXFast.metalKernel(
        name: "inkling2_mxfp8_tile_verify_1152",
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
            const device uint4* s = ((const device uint4*)src) + ((size_t(e) * N + row) * 36u + ks) * 2u;
            const device uint4* d = ((device uint4*)dst) + size_t(tileIdx) * 576u;
            uint bad = 0u;
            #pragma unroll
            for (uint step = 0u; step < 4u; step++) {
                const uint dstOff = (step * 64u + tid) * 2u;
                const uint4 a0 = d[dstOff], b0 = s[step * 16u];
                const uint4 a1 = d[dstOff + 1u], b1 = s[step * 16u + 1u];
                if (a0.x != b0.x || a0.y != b0.y || a0.z != b0.z || a0.w != b0.w) bad++;
                if (a1.x != b1.x || a1.y != b1.y || a1.z != b1.z || a1.w != b1.w) bad++;
            }
            if (ks < 4u) {
                const uint dstOff = (256u + lr * 4u + ks) * 2u;
                const uint4 a0 = d[dstOff], b0 = s[64u];
                const uint4 a1 = d[dstOff + 1u], b1 = s[65u];
                if (a0.x != b0.x || a0.y != b0.y || a0.z != b0.z || a0.w != b0.w) bad++;
                if (a1.x != b1.x || a1.y != b1.y || a1.z != b1.z || a1.w != b1.w) bad++;
            }
            if (bad != 0u) {
                atomic_fetch_add_explicit((device atomic_uint*)mismatches, bad, memory_order_relaxed);
            }
            """)

    static func encodeAndVerify(_ weight: MLXArray, k: Int, format: Inkling2ExpertFormat) -> Inkling2ExpertTileBank? {
        guard weight.ndim == 3, weight.dtype == .uint32 else { return nil }
        let e = weight.dim(0)
        let n = weight.dim(1)
        let wCols = weight.dim(2)
        guard e >= 1, n % 8 == 0 else { return nil }
        let totalTiles = e * (n / 8)
        let prm = MLXArray([UInt32(e), UInt32(n), UInt32(k), 0, 0, 0, 0, 0], [8])
        switch format {
        case .nvfp4:
            guard wCols == k / 8 else { return nil }
            if k == 2304 {
                let packed = packNVFP4_2304(
                    [weight, prm],
                    grid: (totalTiles * 64, 1, 1), threadGroup: (64, 1, 1),
                    outputShapes: [[e, n / 8, 9, 256]], outputDTypes: [.uint32])[0]
                let mm = verifyNVFP4_2304(
                    [packed, weight, prm],
                    grid: (totalTiles * 64, 1, 1), threadGroup: (64, 1, 1),
                    outputShapes: [[1]], outputDTypes: [.uint32], initValue: 0)[0]
                eval(packed, mm)
                guard mm.item(UInt32.self) == 0 else { return nil }
                return Inkling2ExpertTileBank(experts: e, outputs: n, inputs: k, format: .nvfp4, packed: packed)
            } else if k == 1152 {
                let packed = packNVFP4_1152(
                    [weight, prm],
                    grid: (totalTiles * 64, 1, 1), threadGroup: (64, 1, 1),
                    outputShapes: [[e, n / 8, 1152]], outputDTypes: [.uint32])[0]
                let mm = verifyNVFP4_1152(
                    [packed, weight, prm],
                    grid: (totalTiles * 64, 1, 1), threadGroup: (64, 1, 1),
                    outputShapes: [[1]], outputDTypes: [.uint32], initValue: 0)[0]
                eval(packed, mm)
                guard mm.item(UInt32.self) == 0 else { return nil }
                return Inkling2ExpertTileBank(experts: e, outputs: n, inputs: k, format: .nvfp4, packed: packed)
            }
        case .mxfp8:
            guard wCols == k / 4 else { return nil }
            if k == 2304 {
                let packed = packMXFP8_2304(
                    [weight, prm],
                    grid: (totalTiles * 64, 1, 1), threadGroup: (64, 1, 1),
                    outputShapes: [[e, n / 8, 9, 512]], outputDTypes: [.uint32])[0]
                let mm = verifyMXFP8_2304(
                    [packed, weight, prm],
                    grid: (totalTiles * 64, 1, 1), threadGroup: (64, 1, 1),
                    outputShapes: [[1]], outputDTypes: [.uint32], initValue: 0)[0]
                eval(packed, mm)
                guard mm.item(UInt32.self) == 0 else { return nil }
                return Inkling2ExpertTileBank(experts: e, outputs: n, inputs: k, format: .mxfp8, packed: packed)
            } else if k == 1152 {
                let packed = packMXFP8_1152(
                    [weight, prm],
                    grid: (totalTiles * 64, 1, 1), threadGroup: (64, 1, 1),
                    outputShapes: [[e, n / 8, 2304]], outputDTypes: [.uint32])[0]
                let mm = verifyMXFP8_1152(
                    [packed, weight, prm],
                    grid: (totalTiles * 64, 1, 1), threadGroup: (64, 1, 1),
                    outputShapes: [[1]], outputDTypes: [.uint32], initValue: 0)[0]
                eval(packed, mm)
                guard mm.item(UInt32.self) == 0 else { return nil }
                return Inkling2ExpertTileBank(experts: e, outputs: n, inputs: k, format: .mxfp8, packed: packed)
            }
        case .dense:
            break
        }
        return nil
    }
}
