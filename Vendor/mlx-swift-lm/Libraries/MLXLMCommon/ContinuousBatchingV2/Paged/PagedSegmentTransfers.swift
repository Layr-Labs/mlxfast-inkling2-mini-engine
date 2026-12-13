import Foundation
import MLX
import MLXFast

/// Bounded page transfers. A dispatch binds one segment and the request's input
/// or final output, never a concatenation of the pool's native backing.
enum PagedSegmentTransfers {
    /// `DARKBLOOM_PAGED_TRANSFER_V2=0` keeps the stock contiguous-copy scalar transfer kernels.
    static let v2Enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_PAGED_TRANSFER_V2"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    private static let transferHeader = """
        template <typename T> inline vec<T,4> xfer_ld4(const device T* p) {
          return (reinterpret_cast<uintptr_t>(p) & (alignof(vec<T,4>) - 1)) == 0
            ? *reinterpret_cast<const device vec<T,4>*>(p) : vec<T,4>(p[0],p[1],p[2],p[3]);
        }
        template <typename T> inline vec<T,4> xfer_ld4(const constant T* p) { return vec<T,4>(p[0],p[1],p[2],p[3]); }
        template <typename T> inline void xfer_st4(device T* p, vec<T,4> v) {
          if ((reinterpret_cast<uintptr_t>(p) & (alignof(vec<T,4>) - 1)) == 0) *reinterpret_cast<device vec<T,4>*>(p) = v;
          else { p[0]=v[0]; p[1]=v[1]; p[2]=v[2]; p[3]=v[3]; }
        }
        """

    private static let writeBody = """
        const int d0 = int(thread_position_in_grid.x) * V, h = int(thread_position_in_grid.y), r = int(thread_position_in_grid.z);
        const int token = records[r * 3], page = records[r * 3 + 1], slot = records[r * 3 + 2];
        if (page > 0) {
          const int64_t ks = (int64_t)h * keys_strides[0] + (int64_t)token * keys_strides[1] + (int64_t)d0 * keys_strides[2];
          const int64_t vs = (int64_t)h * values_strides[0] + (int64_t)token * values_strides[1] + (int64_t)d0 * values_strides[2];
          const size_t dst = (((size_t)page * H + h) * S + slot) * D + d0;
          device T* out = storage;
          if (V == 8 && keys_strides[2] == 1 && values_strides[2] == 1) {
            vec<T,4> k0 = xfer_ld4(keys + ks), k1 = xfer_ld4(keys + ks + 4);
            vec<T,4> v0 = xfer_ld4(values + vs), v1 = xfer_ld4(values + vs + 4);
            xfer_st4(out + dst, k0); xfer_st4(out + dst + 4, k1);
            xfer_st4(out + VBASE + dst, v0); xfer_st4(out + VBASE + dst + 4, v1);
          } else if (V == 4 && keys_strides[2] == 1 && values_strides[2] == 1) {
            xfer_st4(out + dst, xfer_ld4(keys + ks));
            xfer_st4(out + VBASE + dst, xfer_ld4(values + vs));
          } else {
            const int64_t kd = keys_strides[2], vd = values_strides[2];
            for (int i = 0; i < V; ++i) { out[dst + i] = keys[ks + i * kd]; out[VBASE + dst + i] = values[vs + i * vd]; }
          }
        }
        if (h == 0 && d0 == 0 && r == 0) fence[0] = previous[0] + 1;
        """

    private static let readBody = """
        const int d0 = int(thread_position_in_grid.x) * V, h = int(thread_position_in_grid.y), r = int(thread_position_in_grid.z);
        const int token = records[r * 3], page = records[r * 3 + 1], slot = records[r * 3 + 2], count = output_shape[3];
        const size_t src = (((size_t)page * H + h) * S + slot) * D + d0;
        const size_t dst = ((size_t)h * count + token) * D + d0, vOut = (size_t)H * count * D + dst;
        device T* out = output;
        if (V == 4) {
          xfer_st4(out + dst, xfer_ld4(storage + src));
          xfer_st4(out + vOut, xfer_ld4(storage + VBASE + src));
        } else {
          for (int i = 0; i < V; ++i) { out[dst + i] = storage[src + i]; out[vOut + i] = storage[VBASE + src + i]; }
        }
        if (h == 0 && d0 == 0 && r == 0) fence[0] = previous[0] + 1;
        """

    /// Depends is a buffer alias, not an encoded Metal dependency. A later
    /// Slice may copy that alias, so force one real GPU consumer of the final
    /// transfer fence first. Its read-after-write barrier covers the hidden
    /// in-place destination writes; only four bytes of new output are needed.
    private static let completionKernel = MLXFast.metalKernel(
        name: "cbv2_segment_transfer_complete", inputNames: ["previous"],
        outputNames: ["witness"], source: "witness[0] = previous[0] + 1;",
        ensureRowContiguous: true)

    private static let lock = NSLock()
    nonisolated(unsafe) private static var kernels: [String: MLXFast.MLXFastKernel] = [:]

    private static func kernel(
        reading: Bool, dtype: DType,
        quantization: PagedKVQuantizationConfig? = nil
    ) -> MLXFast.MLXFastKernel {
        let key =
            "cbv2_segment_\(reading ? "read" : "write")_\(dtype)"
            + (quantization.map {
                "_k\($0.keyBits)v\($0.valueBits)g\($0.groupSize)r\($0.rotationBlockSize)"
            } ?? "")
        return lock.withLock {
            if let existing = kernels[key] { return existing }
            let made = MLXFast.metalKernel(
                name: key,
                inputNames: (reading
                    ? ["storage", "records", "output", "previous"]
                    : ["keys", "values", "storage", "records", "previous"])
                    + (quantization == nil ? [] : ["value_base"]),
                outputNames: ["fence"],
                source: quantization == nil
                    ? (reading ? readBody : writeBody)
                    : (reading
                        ? PagedQuantizedTransfers.readBody : PagedQuantizedTransfers.writeBody),
                header: quantization == nil ? transferHeader : PagedQuantizedMetal.header,
                ensureRowContiguous: (reading && quantization == nil) || (!v2Enabled && quantization == nil),
                mutableInputs: [reading ? "output" : "storage"])
            kernels[key] = made
            return made
        }
    }

    /// Pre-builds the segment-read PSO for every segment size class the group can commit: the
    /// read kernel specializes on `VBASE` (the segment's value offset), and segments are committed
    /// lazily as context grows, so each new size class otherwise compiles inside a timed step.
    /// Reads one slot of a private scratch buffer per class; no pool state is touched.
    static func prewarmReads(group: PagedKVGroup) {
        guard let layout = group.segmentLayout, group.key.quantization == nil,
            !group.key.isAsymmetric, group.key.headDim == group.key.valueHeadDim
        else { return }
        let h = group.key.kvHeads, d = group.key.headDim, s = group.pageSize
        let rVec = (v2Enabled && d % 4 == 0) ? 4 : 1
        let rdx = d / rVec, rtx = min(256, rdx), rty = min(h, max(1, 256 / rtx))
        var usable = 1
        while usable <= layout.maximumUsablePages {
            let vbase = (usable + 1) * h * s * d
            let storage = MLXArray.zeros([2 * vbase], dtype: group.dtype)
            let output = MLXArray.zeros([2, 1, h, 1, d], dtype: group.dtype)
            let fence = kernel(reading: true, dtype: group.dtype)(
                [storage, records([0, 0, 0]), output, MLXArray([Int32(0)])],
                template: [("T", group.dtype), ("H", h), ("D", d), ("S", s), ("VBASE", vbase), ("V", rVec)],
                grid: (rdx, h, 1), threadGroup: (rtx, rty, 1),
                outputShapes: [[1]], outputDTypes: [.int32])[0]
            let done = completionKernel(
                [fence], grid: (1, 1, 1), threadGroup: (1, 1, 1),
                outputShapes: [[1]], outputDTypes: [.int32])[0]
            eval(done)
            usable <<= 1
        }
    }

    // The live install uses the stock VBASE-specialized scatter. Exercise
    // every possible class on scratch, never on a warm sequence's pages.
    static func warmLookupScatter(group: PagedKVGroup, keys: MLXArray, values: MLXArray) {
        guard let layout = group.segmentLayout else { return }
        let vec = v2Enabled ? 8 : 1
        let dx = 128 / vec, ty = min(8, 256 / dx)
        let triples = records([0, 1, 0, 1, 1, 1, 2, 1, 2, 3, 1, 3])
        let previous = MLXArray([Int32(0)])
        var usable = 1
        while usable <= layout.maximumUsablePages {
            let base = (usable + 1) * 8 * 16 * 128
            let storage = MLXArray.zeros([2, usable + 1, 8, 16, 128], dtype: .bfloat16)
            let edge = kernel(reading: false, dtype: .bfloat16)(
                [keys, values, storage, triples, previous],
                template: [("T", DType.bfloat16), ("H", 8), ("D", 128), ("S", 16),
                           ("VBASE", base), ("V", vec)],
                grid: (dx, 8, 4), threadGroup: (dx, ty, 1),
                outputShapes: [[1]], outputDTypes: [.int32])[0]
            eval(edge)
            usable <<= 1
        }
    }

    static func records(_ triples: [Int32]) -> MLXArray {
        precondition(triples.count % 3 == 0)
        if triples.count >= 24 { return MLXArray(triples) }
        return MLXArray(triples + Array(repeating: 0, count: 24 - triples.count))
    }

    /// Runtime byte metadata follows the transfer fence's input ownership.
    /// Allocation length must never become a packed shader specialization.
    static func quantizedValueBase(_ segment: PagedKVSegment) -> MLXArray {
        precondition(segment.valueOffset >= 0 && segment.valueOffset <= segment.storage.nbytes)
        return MLXArray([Int64(segment.valueOffset)])
    }

    /// Each record is (input/output token index, local page, slot).
    /// Pages are resolved once per page, not once per token, and records are
    /// appended in place: a whole-history gather at a 30K context used to
    /// allocate a temporary array per token, on every layer of every prompt
    /// chunk. Same records, same order (ascending tokens within a segment).
    static func buckets(group: PagedKVGroup, slots: [Int32]) -> [(PagedKVSegment, [Int32])] {
        let layout = group.segmentLayout!
        let pageSize = Int32(group.pageSize)
        var records: [Int: [Int32]] = [:]
        var run: [Int32] = []
        run.reserveCapacity(slots.count * 3)
        var index = -1
        var local: Int32 = 0
        var lastPage: Int32 = -1
        func flush() {
            guard index >= 0, !run.isEmpty else { return }
            records[index, default: []].append(contentsOf: run)
            run.removeAll(keepingCapacity: true)
        }
        for (token, position) in slots.enumerated() {
            precondition(position >= 0)
            let page = position / pageSize
            if page != lastPage {
                precondition(group.isAllocatable(page))
                let next = layout.segmentIndex(page: page)
                if next != index {
                    flush()
                    index = next
                }
                local = Int32(layout.localPage(page))
                lastPage = page
            }
            run.append(Int32(token))
            run.append(local)
            run.append(position % pageSize)
        }
        flush()
        return records.keys.sorted().map { index in
            guard let segment = group.segments[index] else {
                preconditionFailure("transfer names an uncommitted segment")
            }
            return (segment, records[index]!)
        }
    }

    private static func quantizationTemplate(_ group: PagedKVGroup) -> [(
        String, any KernelTemplateArg
    )] {
        guard let q = group.key.quantization else { return [] }
        return [
            ("G", q.groupSize), ("KB", q.keyBits), ("VB", q.valueBits),
            ("R", q.resolvedRotationBlockSize(headDim: group.key.headDim)),
        ]
    }

    static func write(group: PagedKVGroup, slots: [Int32], keys: MLXArray, values: MLXArray) {
        guard group.writeValidation.validate(keys: keys, values: values, expected: group.dtype)
        else { return }
        guard
            group.writeValidation.validateShape(
                keys: keys, values: values, group: group.key,
                rank: 3, batch: nil, tokens: slots.count)
        else { return }
        if group.key.isAsymmetric {
            PagedAsymmetricTransfers.writeSegmented(
                group: group, slots: slots, keys: keys, values: values)
            return
        }
        precondition(keys.shape == [group.key.kvHeads, slots.count, group.key.headDim])
        precondition(values.shape == keys.shape)
        let k = keys
        let v = values
        let vec: Int
        if group.key.quantization == nil && v2Enabled {
            if group.key.headDim % 8 == 0 { vec = 8 }
            else if group.key.headDim % 4 == 0 { vec = 4 }
            else { vec = 1 }
        } else {
            vec = 1
        }
        let dx = group.key.headDim / vec
        let tx = group.key.quantization == nil ? min(256, dx) : group.key.headDim
        let ty = group.key.quantization == nil ? min(group.key.kvHeads, max(1, 256 / tx)) : 1
        for (segment, triples) in buckets(group: group, slots: slots) {
            let offset = group.key.quantization == nil ? [] : [quantizedValueBase(segment)]
            group.writeFence =
                kernel(reading: false, dtype: group.dtype, quantization: group.key.quantization)(
                    [k, v, segment.storage, records(triples), group.writeFence] + offset,
                    template: [
                        ("T", group.dtype), ("H", group.key.kvHeads),
                        ("D", group.key.headDim), ("S", group.pageSize),
                    ] + (group.key.quantization == nil ? [("VBASE", segment.valueOffset), ("V", vec)] : [])
                        + quantizationTemplate(group),
                    grid: (dx, group.key.kvHeads, triples.count / 3),
                    threadGroup: (tx, ty, 1),
                    outputShapes: [[1]], outputDTypes: [.int32])[0]
        }
    }

    /// `gatherCombined` over an arbitrary list of pool slots (`page * S + slot`):
    /// output `[2, 1, H, slots.count, D]`, token `i` read from `slots[i]`.
    static func gatherSlots(group: PagedKVGroup, slots: [Int32]) -> MLXArray {
        precondition(!group.key.isAsymmetric && group.key.quantization == nil && !slots.isEmpty)
        let h = group.key.kvHeads
        let d = group.key.headDim
        let output = MLXArray.zeros([2, 1, h, slots.count, d], dtype: group.dtype)
        var fence = group.writeFence
        let rVec = (v2Enabled && d % 4 == 0) ? 4 : 1
        let rdx = d / rVec
        let rtx = min(256, rdx)
        let rty = min(h, max(1, 256 / rtx))
        for (segment, triples) in buckets(group: group, slots: slots) {
            fence =
                kernel(reading: true, dtype: group.dtype)(
                    [segment.storage, records(triples), output, fence],
                    template: [
                        ("T", group.dtype), ("H", h), ("D", d),
                        ("S", group.pageSize), ("VBASE", segment.valueOffset), ("V", rVec),
                    ],
                    grid: (rdx, h, triples.count / 3),
                    threadGroup: (rtx, rty, 1),
                    outputShapes: [[1]], outputDTypes: [.int32])[0]
        }
        fence =
            completionKernel(
                [fence], grid: (1, 1, 1), threadGroup: (1, 1, 1),
                outputShapes: [[1]], outputDTypes: [.int32])[0]
        group.writeFence = fence
        return depends(input: output, dependencies: [fence])
    }

    static func gather(group: PagedKVGroup, pages: [Int32], firstSlot: Int, count: Int)
        -> (keys: MLXArray, values: MLXArray)
    {
        if group.key.isAsymmetric {
            return PagedAsymmetricTransfers.gatherSegmented(
                group: group, pages: pages, firstSlot: firstSlot, count: count)
        }
        let ordered = gatherCombined(group: group, pages: pages, firstSlot: firstSlot, count: count)
        return (ordered[0], ordered[1])
    }

    /// Historical owners retain this single output, avoiding two potentially
    /// materializing Slice views. The caller reserves every output/record/fence
    /// before calling and keeps its charge until the captured owner retires.
    /// `publishReadFence: false` requires the owning engine step to block all
    /// successor writes until the private read has completed or drained.
    static func gatherCombined(
        group: PagedKVGroup, pages: [Int32], firstSlot: Int, count: Int,
        publishReadFence: Bool = true, stream: StreamOrDevice = .default
    ) -> MLXArray {
        precondition(
            !group.key.isAsymmetric, "legacy combined gather cannot represent asymmetric roles")
        let h = group.key.kvHeads
        let d = group.key.headDim
        guard count > 0 else {
            return MLXArray.zeros([2, 1, h, 0, d], dtype: group.dtype, stream: stream)
        }
        precondition(firstSlot >= 0 && firstSlot < group.pageSize)
        precondition(pages.count * group.pageSize >= firstSlot + count)
        let slots = (0 ..< count).map { token -> Int32 in
            let offset = firstSlot + token
            return pages[offset / group.pageSize] * Int32(group.pageSize)
                + Int32(offset % group.pageSize)
        }
        let output = MLXArray.zeros([2, 1, h, count, d], dtype: group.dtype, stream: stream)
        var fence = group.writeFence
        let rVec = (group.key.quantization == nil && v2Enabled && d % 4 == 0) ? 4 : 1
        let rdx = d / rVec
        let rtx = group.key.quantization == nil ? min(256, rdx) : d
        let rty = group.key.quantization == nil ? min(h, max(1, 256 / rtx)) : 1
        for (segment, triples) in buckets(group: group, slots: slots) {
            let offset = group.key.quantization == nil ? [] : [quantizedValueBase(segment)]
            fence =
                kernel(reading: true, dtype: group.dtype, quantization: group.key.quantization)(
                    [segment.storage, records(triples), output, fence] + offset,
                    template: [
                        ("T", group.dtype), ("H", h), ("D", d),
                        ("S", group.pageSize),
                    ] + (group.key.quantization == nil ? [("VBASE", segment.valueOffset), ("V", rVec)] : [])
                        + quantizationTemplate(group),
                    grid: (rdx, h, triples.count / 3),
                    threadGroup: (rtx, rty, 1),
                    outputShapes: [[1]], outputDTypes: [.int32], stream: stream)[0]
        }
        fence =
            completionKernel(
                [fence], grid: (1, 1, 1), threadGroup: (1, 1, 1),
                outputShapes: [[1]], outputDTypes: [.int32], stream: stream)[0]
        // Keep the final destination; no second whole-gather allocation.
        if publishReadFence { group.writeFence = fence }
        // MLX Depends inherits its input primitive stream (ops.cpp); host
        // Int32 record arrays have no primitive or stream to drain. Source
        // storage/fence dependencies cross streams through MLX events.
        return depends(input: output, dependencies: [fence])
    }
}
