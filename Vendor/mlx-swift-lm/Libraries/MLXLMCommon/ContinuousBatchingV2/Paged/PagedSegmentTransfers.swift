// Derived from submission 2a0c78e6-4674-4ed9-95f1-117b77a73696's PagedSegmentTransfers.swift (Apache 2.0). Changed for: none; taken unchanged into terrapinelf's union entry.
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

    private static let vec4Header = """
        template <typename Elem>
        inline vec<Elem, 4> cbv2_xfer_load4(const device Elem* ptr) {
            if ((reinterpret_cast<uintptr_t>(ptr) & (alignof(vec<Elem, 4>) - 1)) == 0) {
                return *reinterpret_cast<const device vec<Elem, 4>*>(ptr);
            }
            return vec<Elem, 4>(ptr[0], ptr[1], ptr[2], ptr[3]);
        }

        template <typename Elem>
        inline vec<Elem, 4> cbv2_xfer_load4(const constant Elem* ptr) {
            return vec<Elem, 4>(ptr[0], ptr[1], ptr[2], ptr[3]);
        }

        """

    private static let writeBodyV2 = """
        const int h = int(thread_position_in_grid.y);
        const int d4 = int(thread_position_in_grid.x) * 4;
        const int r = int(thread_position_in_grid.z);
        if (h >= H) {
            return;
        }
        const int token = records[r * 3];
        const int page = records[r * 3 + 1];
        const int slot = records[r * 3 + 2];
        if (page > 0) {
            const int64_t ks = int64_t(h) * keys_strides[0] + int64_t(token) * keys_strides[1] + d4;
            const int64_t vs =
                int64_t(h) * values_strides[0] + int64_t(token) * values_strides[1] + d4;
            const size_t target = (((size_t)page * H + h) * S + slot) * D + d4;
            device T* destination = storage;
            *reinterpret_cast<device vec<T, 4>*>(destination + target) =
                cbv2_xfer_load4(keys + ks);
            *reinterpret_cast<device vec<T, 4>*>(destination + VBASE + target) =
                cbv2_xfer_load4(values + vs);
        }
        if (h == 0 && d4 == 0 && r == 0) fence[0] = previous[0] + 1;
        """

    private static let readBodyV2 = """
        const int h = int(thread_position_in_grid.y);
        const int d4 = int(thread_position_in_grid.x) * 4;
        const int r = int(thread_position_in_grid.z);
        if (h >= H) {
            return;
        }
        const int token = records[r * 3];
        const int page = records[r * 3 + 1];
        const int slot = records[r * 3 + 2];
        const int count = output_shape[3];
        const size_t source = (((size_t)page * H + h) * S + slot) * D + d4;
        const size_t target = ((size_t)h * count + token) * D + d4;
        device T* destination = output;
        *reinterpret_cast<device vec<T, 4>*>(destination + target) =
            cbv2_xfer_load4(storage + source);
        *reinterpret_cast<device vec<T, 4>*>(destination + (size_t)H * count * D + target) =
            cbv2_xfer_load4(storage + VBASE + source);
        if (h == 0 && d4 == 0 && r == 0) fence[0] = previous[0] + 1;
        """

    private static let writeBody = """
        const int h = int(thread_position_in_grid.y);
        const int d = int(thread_position_in_grid.x);
        const int r = int(thread_position_in_grid.z);
        const int token = records[r * 3];
        const int page = records[r * 3 + 1];
        const int slot = records[r * 3 + 2];
        const int n = keys_shape[1];
        if (page > 0) {
            const size_t source = ((size_t)h * n + token) * D + d;
            const size_t target = (((size_t)page * H + h) * S + slot) * D + d;
            device T* destination = storage;
            destination[target] = keys[source];
            destination[VBASE + target] = values[source];
        }
        if (h == 0 && d == 0 && r == 0) fence[0] = previous[0] + 1;
        """

    private static let readBody = """
        const int h = int(thread_position_in_grid.y);
        const int d = int(thread_position_in_grid.x);
        const int r = int(thread_position_in_grid.z);
        const int token = records[r * 3];
        const int page = records[r * 3 + 1];
        const int slot = records[r * 3 + 2];
        const int count = output_shape[3];
        const size_t source = (((size_t)page * H + h) * S + slot) * D + d;
        const size_t target = ((size_t)h * count + token) * D + d;
        device T* destination = output;
        destination[target] = storage[source];
        destination[(size_t)H * count * D + target] = storage[VBASE + source];
        if (h == 0 && d == 0 && r == 0) fence[0] = previous[0] + 1;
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
        quantization: PagedKVQuantizationConfig? = nil,
        vec4Strided: Bool = false
    ) -> MLXFast.MLXFastKernel {
        let key =
            "cbv2_segment_\(reading ? "read" : "write")_\(dtype)"
            + (vec4Strided ? "_v4s" : "")
            + (quantization.map {
                "_k\($0.keyBits)v\($0.valueBits)g\($0.groupSize)r\($0.rotationBlockSize)"
            } ?? "")
        return lock.withLock {
            if let existing = kernels[key] { return existing }
            let source: String
            let header: String
            let ensureContig: Bool
            if quantization == nil {
                if vec4Strided {
                    source = reading ? readBodyV2 : writeBodyV2
                    header = vec4Header
                    ensureContig = false
                } else {
                    source = reading ? readBody : writeBody
                    header = ""
                    ensureContig = true
                }
            } else {
                source = reading
                    ? PagedQuantizedTransfers.readBody : PagedQuantizedTransfers.writeBody
                header = PagedQuantizedMetal.header
                ensureContig = false
            }
            let made = MLXFast.metalKernel(
                name: key,
                inputNames: (reading
                    ? ["storage", "records", "output", "previous"]
                    : ["keys", "values", "storage", "records", "previous"])
                    + (quantization == nil ? [] : ["value_base"]),
                outputNames: ["fence"],
                source: source,
                header: header,
                ensureRowContiguous: ensureContig,
                mutableInputs: [reading ? "output" : "storage"])
            kernels[key] = made
            return made
        }
    }

    static func records(_ triples: [Int32]) -> MLXArray {
        precondition(triples.count % 3 == 0)
        return MLXArray(triples + Array(repeating: 0, count: max(0, 24 - triples.count)))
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
        let d = group.key.headDim
        let h = group.key.kvHeads
        let canVec4 =
            Self.v2Enabled && group.key.quantization == nil && (d & 3) == 0
            && k.strides[2] == 1 && v.strides[2] == 1
        for (segment, triples) in buckets(group: group, slots: slots) {
            let useVec4 = canVec4 && (segment.valueOffset & 3) == 0
            let offset = group.key.quantization == nil ? [] : [quantizedValueBase(segment)]
            let (gridX, gridY, tgX, tgY): (Int, Int, Int, Int)
            if useVec4 {
                let d4 = d >> 2
                tgX = min(256, d4)
                tgY = (d4 <= 64 && h >= 4) ? 4 : 1
                gridX = d4
                gridY = ((h + tgY - 1) / tgY) * tgY
            } else {
                gridX = d
                gridY = h
                tgX = group.key.quantization == nil ? min(256, d) : d
                tgY = 1
            }
            group.writeFence =
                kernel(
                    reading: false, dtype: group.dtype, quantization: group.key.quantization,
                    vec4Strided: useVec4)(
                    [k, v, segment.storage, records(triples), group.writeFence] + offset,
                    template: [
                        ("T", group.dtype), ("H", h),
                        ("D", d), ("S", group.pageSize),
                    ] + (group.key.quantization == nil ? [("VBASE", segment.valueOffset)] : [])
                        + quantizationTemplate(group),
                    grid: (gridX, gridY, triples.count / 3),
                    threadGroup: (tgX, tgY, 1),
                    outputShapes: [[1]], outputDTypes: [.int32])[0]
        }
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
        let canVec4 = Self.v2Enabled && group.key.quantization == nil && (d & 3) == 0
        for (segment, triples) in buckets(group: group, slots: slots) {
            let useVec4 = canVec4 && (segment.valueOffset & 3) == 0
            let offset = group.key.quantization == nil ? [] : [quantizedValueBase(segment)]
            let (gridX, gridY, tgX, tgY): (Int, Int, Int, Int)
            if useVec4 {
                let d4 = d >> 2
                tgX = min(256, d4)
                tgY = (d4 <= 64 && h >= 4) ? 4 : 1
                gridX = d4
                gridY = ((h + tgY - 1) / tgY) * tgY
            } else {
                gridX = d
                gridY = h
                tgX = group.key.quantization == nil ? min(256, d) : d
                tgY = 1
            }
            fence =
                kernel(
                    reading: true, dtype: group.dtype, quantization: group.key.quantization,
                    vec4Strided: useVec4)(
                    [segment.storage, records(triples), output, fence] + offset,
                    template: [
                        ("T", group.dtype), ("H", h), ("D", d),
                        ("S", group.pageSize),
                    ] + (group.key.quantization == nil ? [("VBASE", segment.valueOffset)] : [])
                        + quantizationTemplate(group),
                    grid: (gridX, gridY, triples.count / 3),
                    threadGroup: (tgX, tgY, 1),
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
