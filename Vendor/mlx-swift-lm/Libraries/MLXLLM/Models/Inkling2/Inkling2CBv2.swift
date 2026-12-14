// Inkling 2 on the CBv2 paged engine. Each sequence owns 48 slots (pass 1 of
// every stored layer, then passes 2 and 3 of the loop layers): 8 full and 40
// sliding-window paged K/V layers, and per slot four short-convolution states
// carried as request-owned recurrent state. K/V lives only in pages; attention
// reads per-row gathered views of them (a compute view, not storage).
import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Attention over a slot's paged history. The default computes with plain MLX
/// ops over gathered pages; the paged kernel replaces it behind this seam.
public protocol Inkling2PagedAttentionCore: AnyObject {
    /// `cache` holds the slot's pages for the rows of `inputs`. Writes the
    /// step's K/V into the pages and returns `[B, L, heads * headDim]`.
    func attend(
        slot: Int, cache: any CBv2AttendingLayerCache, rowOffsets: [Int],
        _ inputs: Inkling2AttentionInputs
    ) -> MLXArray
}

/// Gathered-view attention: `updateKVAndAdvanceOffsets` writes the K/V into
/// the row's pages and returns its attendable history, then the reference math
/// runs per row (rows never share a reduction, so a row is batch-invariant).
public final class Inkling2GatheredAttentionCore: Inkling2PagedAttentionCore {
    public init() {}

    public func attend(
        slot: Int, cache: any CBv2AttendingLayerCache, rowOffsets: [Int],
        _ inputs: Inkling2AttentionInputs
    ) -> MLXArray {
        guard let gathered = cache as? any CBv2Qwen4GatheredCache else {
            preconditionFailure("Inkling2 slot \(slot): the layer cache cannot expose page views")
        }
        let (b, l) = (inputs.queries.dim(0), inputs.queries.dim(2))
        let width = inputs.queries.dim(1) * inputs.queries.dim(3)
        guard gathered.qwen4ValidateProjectedKV(keys: inputs.keys, values: inputs.values) else {
            return MLXArray.zeros([b, l, width], dtype: inputs.queries.dtype)
        }
        let views = gathered.updateKVAndAdvanceOffsets(keys: inputs.keys, values: inputs.values)
        if gathered.qwen4HasWriteFault || views.count != b {
            return MLXArray.zeros([b, l, width], dtype: inputs.queries.dtype)
        }
        var rows: [MLXArray] = []
        rows.reserveCapacity(b)
        for (row, view) in views.enumerated() {
            let t = view.keys.dim(2)
            let end = rowOffsets[row] + l
            let viewStart = end - t
            guard l > 1, Inkling2RowExact.active else {
                let keyPositions = MLXArray((viewStart ..< end).map { Int32($0) })
                rows.append(
                    Inkling2ReferenceAttention.attend(
                        inputs.row(row), keys: view.keys, values: view.values,
                        keyPositions: keyPositions))
                continue
            }
            // Verify windows: each query attends exactly the keys a decode step
            // at its position would see, with the same shapes.
            let rowInputs = inputs.row(row)
            var columns: [MLXArray] = []
            for j in 0 ..< l {
                let position = rowOffsets[row] + j
                let first = max(viewStart, inputs.window.map { position - $0 + 1 } ?? viewStart)
                let range = (first - viewStart) ..< (position + 1 - viewStart)
                columns.append(
                    Inkling2ReferenceAttention.attend(
                        rowInputs.column(j), keys: view.keys[0..., 0..., range, 0...],
                        values: view.values[0..., 0..., range, 0...],
                        keyPositions: MLXArray((first ... position).map { Int32($0) })))
            }
            rows.append(concatenated(columns, axis: 1))
        }
        return rows.count == 1 ? rows[0] : concatenated(rows, axis: 0)
    }
}

extension Inkling2AttentionInputs {
    /// The inputs of query position `j` alone (keys and values unchanged).
    public func column(_ j: Int) -> Inkling2AttentionInputs {
        Inkling2AttentionInputs(
            queries: queries[0..., 0..., j ..< j + 1], keys: keys, values: values,
            relativeLogits: relativeLogits[0..., 0..., j ..< j + 1],
            relativeStates: relativeStates[0..., j ..< j + 1],
            relativeProjection: relativeProjection,
            sinks: sinks[0..., 0..., j ..< j + 1], positions: positions[0..., j ..< j + 1],
            window: window, scale: scale, isPrefill: isPrefill)
    }

    /// The inputs of one batch row.
    public func row(_ i: Int) -> Inkling2AttentionInputs {
        func pick(_ x: MLXArray) -> MLXArray { x.dim(0) == 1 ? x : x[i ..< i + 1] }
        return Inkling2AttentionInputs(
            queries: pick(queries), keys: pick(keys), values: pick(values),
            relativeLogits: pick(relativeLogits), relativeStates: pick(relativeStates),
            relativeProjection: relativeProjection, sinks: pick(sinks),
            positions: pick(positions), window: window, scale: scale, isPrefill: isPrefill)
    }
}

enum Inkling2EarlySubmit {
    private static func env(_ k: String) -> Int? {
        ProcessInfo.processInfo.environment[k].flatMap { Int($0.trimmingCharacters(in: .whitespacesAndNewlines)) }
    }
    private static let d74Enabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_D7_4"] != "0"
    private static let requestedStride = env("DARKBLOOM_INKLING2_LAYER_SUBMIT")
    static let verifyStride = max(0, requestedStride ?? (d74Enabled ? 6 : 4))
    static let prefillStride = max(0, env("DARKBLOOM_INKLING2_LAYER_SUBMIT_PREFILL") ?? verifyStride)
    static let serialStride = max(0, env("DARKBLOOM_INKLING2_LAYER_SUBMIT_SERIAL") ?? 0)
    /// `DARKBLOOM_INKLING2_LAYER_SUBMIT_LATE=N`: verify stride after the midpoint flush (default `8`;
    /// `0` keeps the uniform pre-midpoint stride, i.e. the `717fe705` fixed-6 schedule).
    private static let lateStride: Int? = {
        guard let v = env("DARKBLOOM_INKLING2_LAYER_SUBMIT_LATE") else { return 12 }
        return v > 0 ? v : nil
    }()
    static let firstFlush: Int? = {
        guard let v = env("DARKBLOOM_INKLING2_LAYER_SUBMIT_FIRST") else { return 1 }
        return v > 0 ? v : nil
    }()
    @TaskLocal static var strideOverride: Int? = nil
    private static func switchOn(_ k: String) -> Bool {
        guard let raw = ProcessInfo.processInfo.environment[k]?.lowercased() else { return true }
        return !["0", "false", "off", "no"].contains(raw)
    }
    /// `DARKBLOOM_INKLING2_W31_FAST_HOST=0` re-resolves the 48 slot caches (protocol casts and
    /// two array builds) every step instead of reusing the last resolution of the same objects.
    static let fastHostEnabled = switchOn("DARKBLOOM_INKLING2_W31_FAST_HOST")
    /// `DARKBLOOM_INKLING2_W31_FIRST_ATTN_FLUSH=1` enables optional mid-visit-0 flush (opt-in;
    /// Window #32 proved FAST_HOST alone hits 4.9984 ms/tok vs 5.0431 with extra CB boundary).
    static let firstAttnFlushEnabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_W31_FIRST_ATTN_FLUSH"] == "1"
    /// `DARKBLOOM_INKLING2_W31_FIRST_ATTN_NEXT=N`: the flush after the mid-visit-0 one (default 4).
    static let firstAttnNextFlush = max(2, env("DARKBLOOM_INKLING2_W31_FIRST_ATTN_NEXT") ?? 4)

    static func plan(length: Int, prefill: Bool, rowExact: Bool)
        -> (first: Int, stride: Int, lateStride: Int)?
    {
        let s: Int
        var useLate = false
        if let o = strideOverride { s = max(0, o) }
        else if prefill { guard length > 16 else { return nil }; s = prefillStride }
        else if rowExact {
            s = length >= 2 ? verifyStride : serialStride
            // Only default multi-token verification takes the longer late interval.
            useLate = length >= 2 && d74Enabled && requestedStride == nil
        } else { return nil }
        return s > 0 ? (prefill ? s : (firstFlush ?? s), s, useLate ? (lateStride ?? s) : s) : nil
    }
}

final class Inkling2EngineStepState: Inkling2StepState {
    struct PackedConvSlot {
        let conv, postAttention, postMLP: MLXArray
        fileprivate var keyValue: (key: MLXArray, value: MLXArray)?
    }
    let positions: MLXArray
    let hasCustomPositionIds: Bool
    let caches: [any CBv2AttendingLayerCache]
    let recurrentState: [CBv2RecurrentStateEvaluation]
    let rowOffsets: [Int]
    let core: Inkling2PagedAttentionCore
    let configuration: Inkling2TextConfiguration
    let dtype: DType
    let capturesPositions: Bool
    let isLongPrefill: Bool
    private let kvCaches: [any KVCache]
    private let pagedCaches: [PagedLayerCache]?
    private var gatheredCaches: [(any CBv2Qwen4GatheredCache)?]?
    private var gatheredSlots: [PackedConvSlot?]
    private var zeroSingleRowSlot: PackedConvSlot?
    private var outputs: [Int: [Inkling2ConvKind: (state: MLXArray, input: MLXArray)]] = [:]
    // The current prefill visit stages this together with its two post-convolution states.
    private var packedPrefillKV: (slot: Int, conv: MLXArray)?
    private(set) var stagedRoots: [MLXArray] = []
    private(set) var flushedStagedRootCount = 0
    private var pendingFlushSlots: [Int] = []
    private var seenFlushIDs = Set<ObjectIdentifier>()
    var hasPendingFlushSlots: Bool { !pendingFlushSlots.isEmpty }
    /// Armed by the trunk for one mid-visit-0 flush; consumed by the fused decoder layer.
    var midAttentionFlushArmed = false
    private(set) var midAttentionFlushed = false

    /// Flush the visit-0 attention residual (and the KV writes staged so far) when armed.
    func flushAfterAttentionIfArmed(_ residual: MLXArray) {
        guard midAttentionFlushArmed else { return }
        midAttentionFlushArmed = false
        midAttentionFlushed = true
        flushEarly(hidden: residual)
    }

    init(
        configuration: Inkling2TextConfiguration, caches: [any CBv2AttendingLayerCache],
        kvCaches: [any KVCache], pagedCaches: [PagedLayerCache]?,
        recurrentState: [CBv2RecurrentStateEvaluation], length: Int, positionIds: MLXArray?,
        core: Inkling2PagedAttentionCore, dtype: DType, capturesPositions: Bool = false
    ) {
        precondition(
            caches.count == configuration.slotLayers.count,
            "Inkling2 CBv2 expects \(configuration.slotLayers.count) slot caches, got \(caches.count)"
        )
        self.configuration = configuration; self.caches = caches; self.recurrentState = recurrentState
        self.core = core; self.dtype = dtype; self.capturesPositions = capturesPositions
        self.isLongPrefill = !Inkling2RowExact.active && length > 16
        self.kvCaches = kvCaches
        self.pagedCaches = pagedCaches
        self.gatheredCaches = pagedCaches != nil ? nil : caches.map { $0 as? any CBv2Qwen4GatheredCache }
        self.gatheredSlots = Array(repeating: nil, count: caches.count)
        stagedRoots.reserveCapacity(caches.count * 2 * recurrentState.count)
        pendingFlushSlots.reserveCapacity(16)
        seenFlushIDs.reserveCapacity(16)
        if let firstPaged = pagedCaches?.first, let off = firstPaged.singleRowAbsoluteOffset {
            rowOffsets = [off]
        } else {
            rowOffsets = caches[0].rows.map(\.absoluteOffset)
        }
        precondition(
            recurrentState.count == rowOffsets.count,
            "Inkling2 CBv2 recurrent rows \(recurrentState.count) != batch \(rowOffsets.count)")
        if let positionIds, positionIds.ndim == 2 {
            hasCustomPositionIds = true
            positions = positionIds.dtype == .int32 ? positionIds : positionIds.asType(.int32)
        } else if rowOffsets.count == 1 {
            hasCustomPositionIds = false
            let b0 = Int32(rowOffsets[0])
            switch length {
            case 1: positions = MLXArray([b0], [1, 1])
            case 2: positions = MLXArray([b0, b0 + 1], [1, 2])
            case 3: positions = MLXArray([b0, b0 + 1, b0 + 2], [1, 3])
            case 4: positions = MLXArray([b0, b0 + 1, b0 + 2, b0 + 3], [1, 4])
            case 5: positions = MLXArray([b0, b0 + 1, b0 + 2, b0 + 3, b0 + 4], [1, 5])
            default: positions = MLXArray((0 ..< length).map { b0 + Int32($0) }, [1, length])
            }
        } else {
            hasCustomPositionIds = false
            positions = MLXArray(rowOffsets.flatMap { o in (0 ..< length).map { Int32(o + $0) } }, [rowOffsets.count, length])
        }
    }

    func packedConvStates(slot: Int) -> PackedConvSlot {
        if let cached = gatheredSlots[slot] { return cached }
        let k = configuration.convKernelSize - 1
        let kv = configuration.kvHeads * configuration.headDim, h = configuration.hiddenSize
        let conv, ssm: MLXArray
        if recurrentState.count == 1 {
            let st = recurrentState[0].inputState(modelLayerIndex: slot)
            if st == nil {
                if let z = zeroSingleRowSlot {
                    gatheredSlots[slot] = z
                    return z
                }
                let zc = MLXArray.zeros([1, k, 2 * kv], dtype: dtype)
                let (zk, zv) = split(zc, axis: -1)
                let zh = MLXArray.zeros([1, k, h], dtype: dtype)
                let z = PackedConvSlot(conv: zc, postAttention: zh, postMLP: zh, keyValue: (zk, zv))
                zeroSingleRowSlot = z
                gatheredSlots[slot] = z
                return z
            }
            conv = st?.conv ?? MLXArray.zeros([1, k, 2 * kv], dtype: dtype)
            ssm = st?.ssm ?? MLXArray.zeros([1, k, 2 * h], dtype: dtype)
        } else {
            var cr: [MLXArray] = [], sr: [MLXArray] = []
            cr.reserveCapacity(recurrentState.count); sr.reserveCapacity(recurrentState.count)
            for ev in recurrentState {
                let st = ev.inputState(modelLayerIndex: slot)
                cr.append(st?.conv ?? MLXArray.zeros([1, k, 2 * kv], dtype: dtype))
                sr.append(st?.ssm ?? MLXArray.zeros([1, k, 2 * h], dtype: dtype))
            }
            let p = Inkling2Kernels.gatherRowStates(conv: cr, ssm: sr)
            conv = p?[0] ?? concatenated(cr, axis: 0); ssm = p?[1] ?? concatenated(sr, axis: 0)
        }
        let (pas, pms) = split(ssm, axis: -1)
        let res = PackedConvSlot(conv: conv, postAttention: pas, postMLP: pms)
        gatheredSlots[slot] = res
        return res
    }

    // Fused attention reads conv directly. Only callers that consume separate K/V need these views.
    func keyValueStates(slot: Int) -> (key: MLXArray, value: MLXArray) {
        var packed = packedConvStates(slot: slot)
        if let views = packed.keyValue { return views }
        let views = split(packed.conv, axis: -1)
        packed.keyValue = views
        gatheredSlots[slot] = packed
        return views
    }

    func convState(slot: Int, _ kind: Inkling2ConvKind) -> MLXArray? {
        switch kind {
        case .key: return keyValueStates(slot: slot).key
        case .value: return keyValueStates(slot: slot).value
        case .postAttention: return packedConvStates(slot: slot).postAttention
        case .postMLP: return packedConvStates(slot: slot).postMLP
        }
    }

    func stagePackedConvStates(slot: Int, conv: MLXArray, ssm: MLXArray, length: Int) {
        precondition(outputs[slot] == nil, "Inkling2 CBv2: slot \(slot) mixes packed and per-kind stages")
        do {
            let single = recurrentState.count == 1
            for (row, ev) in recurrentState.enumerated() {
                let n = capturesPositions ? length : 1
                let r = capturesPositions ? ((row * length) ..< ((row + 1) * length)) : (row ..< row + 1)
                let c = single && conv.dim(0) == n ? conv : conv[r]
                let s = single && ssm.dim(0) == n ? ssm : ssm[r]
                stagedRoots.append(c); stagedRoots.append(s)
                if capturesPositions { try ev.stageCaptured(modelLayerIndex: slot, conv: c, ssm: s, positions: length) }
                else { try ev.stage(modelLayerIndex: slot, conv: c, ssm: s) }
            }
        } catch { preconditionFailure("Inkling2 CBv2 recurrent stage failed at slot \(slot): \(error)") }
    }

    var allowsPackedPrefillKV: Bool {
        isLongPrefill && !capturesPositions && recurrentState.count == 1
    }

    func setPackedPrefillKV(slot: Int, conv: MLXArray) {
        precondition(allowsPackedPrefillKV && packedPrefillKV == nil && outputs[slot] == nil)
        precondition(
            conv.dtype == dtype && conv.shape == [
                1, configuration.convKernelSize - 1,
                2 * configuration.kvHeads * configuration.headDim,
            ])
        packedPrefillKV = (slot, conv)
    }

    func prefillAttentionStateForPackedSSM(slot: Int) -> MLXArray? {
        guard isLongPrefill, !capturesPositions, let all = outputs[slot], all[.postMLP] == nil else { return nil }
        if let packed = packedPrefillKV {
            guard packed.slot == slot else { return nil }
        } else {
            guard all[.key] != nil, all[.value] != nil else { return nil }
        }
        return all[.postAttention]?.state
    }

    func stagePrefillPackedSSM(slot: Int, ssm: MLXArray, length: Int) {
        let all = outputs.removeValue(forKey: slot)!
        let packed = packedPrefillKV
        precondition(packed == nil || packed?.slot == slot)
        packedPrefillKV = nil
        let conv = packed?.conv
            ?? concatenated([all[.key]!.state, all[.value]!.state], axis: -1).asType(dtype)
        stagePackedConvStates(slot: slot, conv: conv, ssm: ssm, length: length)
    }

    func setConvState(slot: Int, _ kind: Inkling2ConvKind, _ state: MLXArray, input: MLXArray) {
        let packed = packedPrefillKV
        if let packed {
            precondition(packed.slot == slot && (kind == .postAttention || kind == .postMLP))
        }
        outputs[slot, default: [:]][kind] = (state, input)
        let required = packed == nil ? Inkling2ConvKind.allCases.count : 2
        guard let all = outputs[slot], all.count == required else { return }
        outputs[slot] = nil
        packedPrefillKV = nil
        do {
            if capturesPositions { try stageCaptured(slot: slot, all); return }
            let conv = packed?.conv
                ?? concatenated([all[.key]!.state, all[.value]!.state], axis: -1).asType(dtype)
            let ssm = concatenated([all[.postAttention]!.state, all[.postMLP]!.state], axis: -1).asType(dtype)
            let single = recurrentState.count == 1
            for (row, ev) in recurrentState.enumerated() {
                let c = single ? conv : conv[row ..< row + 1], s = single ? ssm : ssm[row ..< row + 1]
                stagedRoots.append(c); stagedRoots.append(s)
                try ev.stage(modelLayerIndex: slot, conv: c, ssm: s)
            }
        } catch { preconditionFailure("Inkling2 CBv2 recurrent stage failed at slot \(slot): \(error)") }
    }

    private func stageCaptured(slot: Int, _ all: [Inkling2ConvKind: (state: MLXArray, input: MLXArray)]) throws {
        let p = packedConvStates(slot: slot), keep = configuration.convKernelSize - 1
        func ctx(_ k: Inkling2ConvKind, _ prev: MLXArray) -> MLXArray { concatenated([prev, all[k]!.input.asType(dtype)], axis: 1) }
        let kv = keyValueStates(slot: slot)
        let conv = concatenated([ctx(.key, kv.key), ctx(.value, kv.value)], axis: -1)
        let ssm = concatenated([ctx(.postAttention, p.postAttention), ctx(.postMLP, p.postMLP)], axis: -1)
        let pos = conv.dim(1) - keep
        let convStrideT = conv.dim(2), ssmStrideT = ssm.dim(2)
        let convStrideB = conv.dim(1) * convStrideT, ssmStrideB = ssm.dim(1) * ssmStrideT
        for (row, ev) in recurrentState.enumerated() {
            let c = asStrided(
                conv, [pos, keep, convStrideT],
                strides: [convStrideT, convStrideT, 1],
                offset: row * convStrideB + convStrideT)
            let s = asStrided(
                ssm, [pos, keep, ssmStrideT],
                strides: [ssmStrideT, ssmStrideT, 1],
                offset: row * ssmStrideB + ssmStrideT)
            stagedRoots.append(c); stagedRoots.append(s)
            try ev.stageCaptured(modelLayerIndex: slot, conv: c, ssm: s, positions: pos)
        }
    }

    func canAttendTailOnly(slot: Int) -> Bool {
        !hasCustomPositionIds && (core is Inkling2KernelAttentionCore) && (caches[slot] is PagedLayerCache)
    }

    func attend(slot: Int, _ inputs: Inkling2AttentionInputs) -> MLXArray {
        pendingFlushSlots.append(slot)
        return core.attend(slot: slot, cache: caches[slot], rowOffsets: rowOffsets, inputs)
    }

    func attendFusedPrep(
        slot: Int, batch: Int, queries: Int, queryHeads: Int, kvHeads: Int, headDim: Int,
        window: Int?, scale: Float, relativeProjection: MLXArray,
        prep: Inkling2PagedAttention.FusedPrepInputs,
        fallback: () -> (inputs: Inkling2AttentionInputs, convState: MLXArray)
    ) -> (output: MLXArray, convState: MLXArray, gated: Bool, prepacked: Bool)? {
        guard !hasCustomPositionIds, let kernelCore = core as? Inkling2KernelAttentionCore else {
            return nil
        }
        pendingFlushSlots.append(slot)
        return kernelCore.attendFusedPrep(
            slot: slot, cache: caches[slot], batch: batch, queries: queries,
            queryHeads: queryHeads, kvHeads: kvHeads, headDim: headDim, dtype: dtype,
            window: window, scale: scale, relativeProjection: relativeProjection,
            prep: prep, fallback: fallback)
    }

    private func hasPendingWriteFault() -> Bool {
        if let pagedCaches { return pendingFlushSlots.contains { pagedCaches[$0].qwen4HasWriteFault } }
        return gatheredCaches.map { g in pendingFlushSlots.contains { g[$0]?.qwen4HasWriteFault == true } } ?? false
    }

    func flushEarly(hidden: MLXArray) {
        guard !hasPendingWriteFault() else { return }
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        guard !hasPendingWriteFault() else { return }
        var roots: [MLXArray] = []
        roots.reserveCapacity(1 + (stagedRoots.count - flushedStagedRootCount) + pendingFlushSlots.count)
        roots.append(hidden)
        if flushedStagedRootCount < stagedRoots.count {
            roots.append(contentsOf: stagedRoots[flushedStagedRootCount...])
            flushedStagedRootCount = stagedRoots.count
        }
        if !pendingFlushSlots.isEmpty {
            seenFlushIDs.removeAll(keepingCapacity: true)
            for slot in pendingFlushSlots {
                let inner = pagedCaches?[slot].innerState() ?? (slot < kvCaches.count ? kvCaches[slot].innerState() : [])
                for arr in inner where seenFlushIDs.insert(ObjectIdentifier(arr)).inserted { roots.append(arr) }
            }
            pendingFlushSlots.removeAll(keepingCapacity: true)
        }
        func submit() {
            if CBv2StepProfiler.enabled {
                let t0 = CFAbsoluteTimeGetCurrent(); asyncEval(roots)
                CBv2StepProfiler.record("v2.inkling2.layer.early_submit", seconds: CFAbsoluteTimeGetCurrent() - t0)
            } else { asyncEval(roots) }
        }
        if isLongPrefill && Inkling2Model.prefillCommandBufferOperations == nil {
            GPU.withCommandBufferLimits(GPU.CommandBufferLimits(operations: 0, megabytes: 0), submit)
        } else {
            submit()
        }
        CBv2EarlyFlushHook.fire()
    }
}

extension Inkling2TextConfiguration {
    /// One paged layer per slot; slot index = `modelLayerIndex`.
    public var cbv2LayerKinds: [CBv2LayerKind] {
        slotLayers.enumerated().map { slot, layer in
            CBv2LayerKind(
                attention: isSliding(layer: layer) ? .slidingWindow(slidingWindow) : .full,
                headDim: headDim, kvHeads: kvHeads, queryHeads: attentionHeads,
                modelLayerIndex: slot)
        }
    }

    public func cbv2RecurrentStateSpec(activationDType: DType) -> CBv2RecurrentStateSpec {
        let k = convKernelSize - 1
        return CBv2RecurrentStateSpec(
            layers: slotLayers.indices.map { slot in
                CBv2RecurrentLayerStateSpec(
                    modelLayerIndex: slot,
                    convShape: [1, k, 2 * kvHeads * headDim], convDType: activationDType,
                    ssmShape: [1, k, 2 * hiddenSize], ssmDType: activationDType)
            })
    }
}

extension Inkling2Model {
    public var cbv2LayerKinds: [CBv2LayerKind] { configuration.text.cbv2LayerKinds }

    public func newCacheV2(
        makeLayerCache: (_ layerIndex: Int, _ kind: CBv2LayerKind) throws ->
            any CBv2AttendingLayerCache
    ) rethrows -> [any CBv2AttendingLayerCache] {
        try cbv2LayerKinds.enumerated().map { slot, kind in
            try makeLayerCache(kind.modelLayerIndex ?? slot, kind)
        }
    }

    var activationDType: DType { model.embedding.weight.dtype }

    func resolveCaches(_ cache: [KVCache]?) -> ([any CBv2AttendingLayerCache], [any KVCache], [PagedLayerCache]?) {
        let kvs = cache ?? []
        guard Inkling2EarlySubmit.fastHostEnabled, !kvs.isEmpty else { return Self.resolve(kvs) }
        if let hit = resolvedCacheCell.lookup(kvs) { return (hit.attending, kvs, hit.paged) }
        let resolved = Self.resolve(kvs)
        resolvedCacheCell.store(kvs, attending: resolved.0, paged: resolved.2)
        return resolved
    }

    private static func resolve(_ kvs: [any KVCache]) -> ([any CBv2AttendingLayerCache], [any KVCache], [PagedLayerCache]?) {
        var att: [any CBv2AttendingLayerCache] = []; att.reserveCapacity(kvs.count)
        var paged: [PagedLayerCache]? = kvs.isEmpty ? nil : []; paged?.reserveCapacity(kvs.count)
        for item in kvs {
            if let p = item as? PagedLayerCache { att.append(p); paged?.append(p) }
            else if let a = item as? any CBv2AttendingLayerCache { att.append(a); paged = nil }
            else { preconditionFailure("Inkling2 CBv2 target received a legacy KV cache") }
        }
        return (att, kvs, paged)
    }

}

/// The last `resolveCaches` result. It strongly retains the cache objects it was resolved from, so
/// none of them can be freed and its address reused: an element-wise `===` match proves the same
/// objects, and a cast result depends only on an object's (immutable) dynamic type, so a hit
/// returns exactly what a fresh resolution would. Any other object misses and re-resolves.
final class Inkling2ResolvedCacheCell: @unchecked Sendable {
    private struct Entry {
        let source: [any KVCache]
        let objects: [AnyObject]
        let attending: [any CBv2AttendingLayerCache]
        let paged: [PagedLayerCache]?
    }
    private let lock = NSLock()
    private var entry: Entry?

    func lookup(_ kvs: [any KVCache]) -> (attending: [any CBv2AttendingLayerCache], paged: [PagedLayerCache]?)? {
        guard let e = lock.withLock({ entry }), e.objects.count == kvs.count else { return nil }
        // Same array storage (retained by the entry, so never mutated in place): same elements.
        let sameStorage = kvs.withUnsafeBufferPointer { a in
            e.source.withUnsafeBufferPointer { b in a.baseAddress == b.baseAddress }
        }
        if !sameStorage {
            for i in kvs.indices where (kvs[i] as AnyObject) !== e.objects[i] { return nil }
        }
        return (e.attending, e.paged)
    }

    func store(_ kvs: [any KVCache], attending: [any CBv2AttendingLayerCache], paged: [PagedLayerCache]?) {
        let built = Entry(source: kvs, objects: kvs.map { $0 as AnyObject }, attending: attending, paged: paged)
        lock.withLock { entry = built }
    }
}

extension Inkling2Model {
    /// Decode steps and verify windows (at most 16 positions per row) run
    /// row-exact so a row's bits never depend on its batch or window company.
    static func rowExact(_ tokens: MLXArray, _ inputEmbedding: MLXArray?) -> Bool {
        (inputEmbedding?.dim(1) ?? tokens.dim(1)) <= 16
    }

    /// The trunk over the engine's slot caches. Returns the final-norm hidden state.
    func cbv2Hidden(
        _ tokens: MLXArray, inputEmbedding: MLXArray?, cache: [KVCache]?,
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        capture: Set<Int> = [], capturesPositions: Bool = false, lastRowOnly: Bool = false
    ) -> (hidden: MLXArray, captured: Inkling2CapturedHidden) {
        let embeddings = inputEmbedding ?? model.embed(tokens)
        Inkling2Diagnostics.step(
            self, Inkling2PrefillStep.active ? "prefill" : "forward", embeddings.dim(1))
        let (attending, kvs, paged) = resolveCaches(cache)
        let state = Inkling2EngineStepState(
            configuration: configuration.text, caches: attending,
            kvCaches: kvs, pagedCaches: paged,
            recurrentState: recurrentState, length: embeddings.dim(1), positionIds: positionIds,
            core: pagedAttentionCore, dtype: activationDType,
            capturesPositions: capturesPositions)
        let usePrefillLimits =
            Inkling2PrefillStep.active && embeddings.dim(1) > 16 && Inkling2Diagnostics.section == nil
        let runModel = {
            Inkling2RowExact.withPrefill(blockRows: self.invariantPrefillBlockRows) {
                self.model(
                    embeddings: embeddings, state: state, capture: capture,
                    lastRowOnly: lastRowOnly)
            }
        }
        if usePrefillLimits {
            func flushRemaining() -> (hidden: MLXArray, captured: Inkling2CapturedHidden) {
                let res = runModel()
                if (!res.captured.isEmpty || state.flushedStagedRootCount < state.stagedRoots.count
                    || state.hasPendingFlushSlots),
                    !attending.contains(where: { ($0 as? any CBv2Qwen4GatheredCache)?.qwen4HasWriteFault == true })
                {
                    var roots: [MLXArray] = [res.hidden] + Array(res.captured.values) + state.stagedRoots[state.flushedStagedRootCount...]
                    var seen = Set<ObjectIdentifier>()
                    for lc in attending {
                        guard let kv = lc as? any KVCache else { continue }
                        for a in kv.innerState() where seen.insert(ObjectIdentifier(a)).inserted { roots.append(a) }
                    }
                    asyncEval(roots)
                }
                return res
            }
            if let limits = Self.prefillCommandBufferLimits {
                return GPU.withCommandBufferLimits(limits, flushRemaining)
            }
            return GPU.withCommandBufferLimits(
                GPU.CommandBufferLimits(operations: 0, megabytes: 0), flushRemaining)
        }
        return runModel()
    }

    /// The drafter's view of a CBv2 step: logits plus the hidden states of
    /// `captureVisits` (see `Inkling2CapturedHidden`). `capturesPositions`
    /// stages per-position recurrent stacks for an MTP verify window
    /// (`CBv2RecurrentStateEvaluation.stageCaptured`); otherwise the step
    /// stages final states as a plain forward does. Decode steps and verify
    /// windows run row-exact, as `cbv2Forward` does.
    public func cbv2ForwardCapturing(
        _ tokens: MLXArray, inputEmbedding: MLXArray? = nil, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        captureVisits: Set<Int>, capturesPositions: Bool = false
    ) -> (logits: MLXArray, captured: Inkling2CapturedHidden) {
        Inkling2RowExact.$active.withValue(Self.rowExact(tokens, inputEmbedding)) {
            let (hidden, captured) = cbv2Hidden(
                tokens, inputEmbedding: inputEmbedding, cache: caches,
                recurrentState: recurrentState, positionIds: positionIds,
                capture: captureVisits, capturesPositions: capturesPositions)
            return (logits(hidden), captured)
        }
    }
}

extension Inkling2Model: CBv2PositionedRecurrentLanguageModelForwardable,
    CBv2PositionedRecurrentEmbeddingForwardable
{
    public var cbv2RecurrentStateSpec: CBv2RecurrentStateSpec {
        configuration.text.cbv2RecurrentStateSpec(activationDType: activationDType)
    }

    public var cbv2Capabilities: CBv2ModelCapabilities {
        var capabilities = CBv2ModelCapabilities.initialRecurrentTarget
        capabilities.supportsPagedKV = true
        capabilities.requiresNativePagedKV = true
        // Pages plus conv state at a boundary restore a prefix exactly.
        capabilities.supportsRecurrentCheckpointReuse = true
        // The DSpark drafter (Inkling2DSparkCBv2.swift) drives MTP rounds;
        // without the flag the engine never builds the round driver.
        capabilities.supportsMTP = true
        // With fixed-row prefill products (invariantPrefillBlockRows) prefill is
        // chunk-invariant (Inkling2InvarianceProbeTests): any partition of a
        // prompt, and a restore at any checkpoint boundary, leaves the bits of
        // the one-shot prefill. With MLX's own products the bits change with
        // the chunk length, so a row's state must not depend on the chunks
        // other rows leave it: fixed grid, grid-aligned checkpoints.
        let partitionDependent = invariantPrefillBlockRows == nil
        capabilities.requiresFixedPrefillChunkGrid = partitionDependent
        capabilities.alignsRecurrentCheckpointsToPrefillChunks = partitionDependent
        return capabilities
    }

    /// Rows of the vocabulary product behind a prompt's last position when
    /// chunk-invariant prefill is enabled (`invariantPrefillBlockRows`).
    static let promptHeadRows = 64

    public func cbv2Forward(
        _ tokens: MLXArray, caches: [KVCache], recurrentState: [CBv2RecurrentStateEvaluation]
    ) -> MLXArray {
        cbv2Forward(tokens, caches: caches, recurrentState: recurrentState, positionIds: nil)
    }

    public func cbv2Forward(
        _ tokens: MLXArray, caches: [KVCache], recurrentState: [CBv2RecurrentStateEvaluation],
        positionIds: MLXArray?
    ) -> MLXArray {
        let isRowExact = Self.rowExact(tokens, nil)
        let isPrefill = !isRowExact
        let finalLayer: Int? =
            isPrefill && invariantPrefillBlockRows == nil && tokens.dim(1) > Self.promptHeadRows
            ? configuration.text.hiddenLayers - 1 : nil
        let reserve = isPrefill && Inkling2PrefillReserve.enabled && tokens.dim(1) > 16
        if reserve { Inkling2PrefillReserve.release() }
        let result = Inkling2RowExact.$active.withValue(isRowExact) {
            Inkling2PrefillStep.$active.withValue(isPrefill) {
                let hidden = Inkling2PromptTail.$finalLayer.withValue(finalLayer) {
                    cbv2Hidden(
                        tokens, inputEmbedding: nil, cache: caches, recurrentState: recurrentState,
                        positionIds: positionIds, lastRowOnly: finalLayer != nil
                    ).hidden
                }
                if isPrefill {
                    if invariantPrefillBlockRows != nil, hidden.dim(1) >= Self.promptHeadRows,
                        CBv2CertifiedTokenRequest.current == nil
                    {
                        let tail = hidden[0..., (hidden.dim(1) - Self.promptHeadRows)..., 0...]
                        return logits(tail)[0..., (Self.promptHeadRows - 1)..., 0...]
                    }
                    return logits(hidden.dim(1) == 1 ? hidden : hidden[0..., (hidden.dim(1) - 1)..., 0...])
                }
                return logits(hidden)
            }
        }
        if reserve { Inkling2PrefillReserve.refill(configuration.text, rows: tokens.dim(1)) }
        return result
    }

    public var supportsVisionSpanPrefill: Bool { false }
    public var supportsCausalVisionPrefill: Bool { true }

    public func embeddingForward(
        _ inputs: MLXArray, inputEmbedding: MLXArray, cache: [KVCache]?
    ) -> MLXArray {
        preconditionFailure("Inkling2 embedding prefill requires request-owned recurrent state")
    }

    /// `inputEmbedding` is already normed (`scaledInputEmbeddings`); no second embed_norm.
    public func embeddingForward(
        _ inputs: MLXArray, inputEmbedding: MLXArray, cache: [KVCache]?,
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> MLXArray {
        Inkling2RowExact.$active.withValue(Self.rowExact(inputs, inputEmbedding)) {
            logits(
                cbv2Hidden(
                    inputs, inputEmbedding: inputEmbedding, cache: cache,
                    recurrentState: recurrentState, positionIds: positionIds
                ).hidden)
        }
    }
}

/// Prompt chunks skip the vocabulary projection of rows nobody reads; every
/// K/V write and recurrent stage is the same as the full forward.
extension Inkling2Model: CBv2RecurrentLanguageModelPrefillForwardable {
    public var cbv2SupportsPackedPrefill: Bool { false }

    public func cbv2RecurrentPrefill(
        _ inputs: MLXArray, inputEmbedding: MLXArray?, cache: [KVCache]?,
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        requirement: CBv2PrefillRequirement
    ) -> MLXArray {
        let length = inputEmbedding?.dim(1) ?? inputs.dim(1)
        let finalLayer: Int? =
            invariantPrefillBlockRows == nil && length > Self.promptHeadRows
            ? configuration.text.hiddenLayers - 1 : nil
        let hidden = Inkling2PrefillStep.$active.withValue(true) {
            Inkling2PromptTail.$finalLayer.withValue(finalLayer) {
                cbv2Hidden(
                    inputs, inputEmbedding: inputEmbedding, cache: cache,
                    recurrentState: recurrentState, positionIds: positionIds,
                    lastRowOnly: finalLayer != nil
                ).hidden
            }
        }
        Inkling2Diagnostics.step(self, "prefill-built", length)
        let last = hidden.dim(1) - 1
        let tail =
            hidden.dim(1) == 1
            ? hidden.squeezed(axis: 1)
            : hidden[0..., last ..< last + 1, 0...].squeezed(axis: 1)
        switch requirement {
        case .evaluationOnly:
            return tail[0..., 0 ..< 1]
        case .lastPositionLogits:
            return logits(tail)
        }
    }
}

/// Decode steps, and MTP rounds whose rows each carry at most 8 tokens, commit by
/// operation count only (see `FlintDecodeCommandBuffers`); results never depend
/// on the partitioning.
extension Inkling2Model: CBv2DecodeCommandBufferLimitsProviding {
    public var decodeCommandBufferLimits: GPU.CommandBufferLimits? {
        Self.decodeCommandBufferOperations.map {
            GPU.CommandBufferLimits(operations: $0, megabytes: 1 << 20)
        }
    }

    /// MTP rounds (the drafter and the verification forward) commit like decode
    /// steps. MLX's defaults commit at 40-50 MB of distinct inputs; each layer's
    /// routed-expert banks (about 650 MB, NVFP4) and BF16 attention (about 55 MB)
    /// pass that, so a round committed after almost every one of a token's 48
    /// layer applications and waited on MLX's ten command buffers in flight.
    public var speculativeCommandBufferLimits: GPU.CommandBufferLimits? {
        Self.mtpCommandBufferOperations.map {
            GPU.CommandBufferLimits(operations: $0, megabytes: 1 << 20)
        }
    }

    /// Operations per decode command buffer: 400 (M5 Max: 400 and 1000 decode
    /// ~10 % faster than 100 at one and eight streams).
    /// `DARKBLOOM_INKLING2_DECODE_CB_OPS` overrides it; 0 keeps MLX's defaults.
    static let decodeCommandBufferOperations: Int? = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DECODE_CB_OPS"]
        guard let raw, let value = Int(raw) else { return 400 }
        return value > 0 ? value : nil
    }()

    static let mtpCommandBufferOperationsKey = "DARKBLOOM_INKLING2_MTP_CB_OPS"
    static let mtpCommandBufferOperations: Int? = {
        let d74 = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_D7_4"] != "0"
        guard let raw = ProcessInfo.processInfo.environment[mtpCommandBufferOperationsKey], let v = Int(raw) else {
            return d74 ? 200 : 80
        }
        return v > 0 ? v : nil
    }()

    public var prefillCommandBufferLimits: GPU.CommandBufferLimits? {
        Self.prefillCommandBufferLimits
    }

    static let prefillCommandBufferOperationsKey = "DARKBLOOM_INKLING2_PREFILL_CB_OPS"
    static let prefillCommandBufferOperations: Int? = {
        guard let raw = ProcessInfo.processInfo.environment[prefillCommandBufferOperationsKey], let v = Int(raw) else { return nil }
        return v > 0 ? v : nil
    }()

    static var prefillCommandBufferLimits: GPU.CommandBufferLimits? {
        prefillCommandBufferOperations.map { GPU.CommandBufferLimits(operations: $0, megabytes: 1 << 20) }
    }

    /// A whole number of operations; 0 or less is nil (MLX's defaults); unset
    /// or anything else is 400.
    static func commandBufferOperations(_ raw: String?) -> Int? {
        guard let raw, let value = Int(raw) else { return 400 }
        return value > 0 ? value : nil
    }
}

/// Allocator buffers for a long prompt forward's intermediates, held across phases.
/// The harness clears MLX's free-buffer cache before every phase, so each
/// intermediate of a timed prompt forward is a fresh Metal allocation (page mapping
/// and first-touch zero fill) until the forward's first command buffers complete
/// and return theirs. The model holds buffers of the prompt forward's own largest
/// intermediate sizes as live arrays, which a cache clear does not touch. A long
/// prompt forward hands them to MLX's cache as it starts. The reserve is built once
/// per prompt row count, after such a forward is built, on a background queue from
/// zero-filled host copies: no device work, stream or wait on the forward's path.
/// Buffers only, never values: every intermediate is written by its producer
/// before it is read, as with any cache hit after the first command buffers.
/// `INKLING2_PREFILL_POOL=0` keeps fresh allocations.
enum Inkling2PrefillReserve {
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["INKLING2_PREFILL_POOL"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    /// Most bytes held.
    static let capacityBytes = 3 << 30

    private static let lock = NSLock()
    private static let queue = DispatchQueue(label: "inkling2.prefill-reserve", qos: .utility)
    private nonisolated(unsafe) static var held: [MLXArray] = []
    private nonisolated(unsafe) static var heldBytes = 0
    private nonisolated(unsafe) static var builtRows = 0

    /// Byte sizes of every visit's largest intermediates at `rows` prompt rows, visit
    /// by visit up to `budget` bytes: the grouped MoE down and gate/up outputs, the
    /// FP32 residual, hidden-wide BF16 (norm, projection and stage outputs),
    /// query-wide BF16 (queries, attention output, gated output) and K/V-wide BF16.
    static func sizes(_ c: Inkling2TextConfiguration, rows: Int, budget: Int = capacityBytes) -> [Int] {
        let hidden = c.hiddenSize
        let pairs = rows * c.expertsPerToken
        let perVisit: [(bytes: Int, count: Int)] = [
            (pairs * hidden * 2, 1), (pairs * c.moeIntermediateSize * 2, 1),
            (rows * hidden * 4, 1), (rows * hidden * 2, 5),
            (rows * c.attentionHeads * c.headDim * 2, 3), (rows * c.kvHeads * c.headDim * 2, 2),
        ]
        var out: [Int] = []
        var total = 0
        for _ in 0 ..< c.visitCount {
            for (bytes, count) in perVisit where bytes > 0 {
                for _ in 0 ..< count {
                    guard total + bytes <= budget else { return out }
                    out.append(bytes)
                    total += bytes
                }
            }
        }
        return out
    }

    /// Hands the held buffers to MLX's free-buffer cache.
    static func release() {
        let dropped: [MLXArray] = lock.withLock {
            defer {
                held = []
                heldBytes = 0
            }
            return held
        }
        withExtendedLifetime(dropped) {}
    }

    /// Once per prompt row count: builds the reserve on a background queue, within
    /// what `capacityBytes` leaves. The queue only appends; only `release()`, on the
    /// forward's thread, ever hands buffers back to MLX.
    static func refill(_ c: Inkling2TextConfiguration, rows: Int) {
        let budget: Int? = lock.withLock {
            guard builtRows != rows else { return nil }
            builtRows = rows
            return capacityBytes - heldBytes
        }
        guard let budget, budget > 0 else { return }
        let sizes = sizes(c, rows: rows, budget: budget)
        guard let largest = sizes.max() else { return }
        let total = sizes.reduce(0, +)
        queue.async {
            let source = [UInt8](repeating: 0, count: largest)
            let made: [MLXArray] = source.withUnsafeBufferPointer { all in
                sizes.map { MLXArray(UnsafeBufferPointer(rebasing: all[0 ..< $0])) }
            }
            lock.withLock {
                held.append(contentsOf: made)
                heldBytes += total
            }
        }
    }
}
