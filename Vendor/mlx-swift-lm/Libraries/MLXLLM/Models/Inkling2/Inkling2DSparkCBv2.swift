import Foundation
import MLX
import MLXLMCommon
import MLXNN

// Target side of the DSpark MTP seam. Every hidden row the engine hands the
// drafter is that position's four captured features, concatenated in
// `target_layer_ids` order: [B, L, 4 * hidden]. Logits come from exactly the
// forward the target runs without the drafter, so drafting never changes them.

extension Inkling2Model: Inkling2DSparkTarget {
    public func dsparkNormedEmbedding(_ ids: MLXArray) -> MLXArray { model.embed(ids) }
    public var dsparkUnembedWeight: MLXArray { lmHead.weight }
    /// The drafter shares the head the certified sampler builds from `lm_head`.
    public func dsparkCertifiedHead() -> Inkling2CertifiedHead? { certifiedHeadIfSupported() }
    public var dsparkEmbeddingParameters: (weight: MLXArray, normWeight: MLXArray, eps: Float)? {
        (model.embedding.weight, model.embeddingNorm.weight, model.embeddingNorm.eps)
    }
}

extension Inkling2Model {
    private static let defaultDSparkVisits = [5, 23, 41, 48]
    private static let defaultDSparkVisitSet: Set<Int> = [5, 23, 41, 48]

    /// The drafter's target visits; the last one is the final-norm output.
    public var dsparkVisits: [Int] {
        if let ids = configuration.mtp?.targetLayerIds { return ids }
        let n = configuration.text.visitCount
        return n == 48 ? Self.defaultDSparkVisits : [5, 23, 41, n]
    }

    private var dsparkVisitSet: Set<Int> {
        let visits = dsparkVisits
        return visits == Self.defaultDSparkVisits ? Self.defaultDSparkVisitSet : Set(visits)
    }

    func dsparkFeatures(_ captured: Inkling2CapturedHidden) -> MLXArray {
        let rows = dsparkVisits.map { visit in
            guard let row = captured[visit] else {
                preconditionFailure("Inkling2 DSpark: visit \(visit) was not captured")
            }
            return row
        }
        if Self.featuresOneCopyEnabled, let one = Self.featuresOneCopy(rows) { return one }
        return concatenated(rows, axis: -1)
    }

    /// Set `DARKBLOOM_INKLING2_FEATURES_ONE_COPY=0` to restore the four concatenation copies.
    static let featuresOneCopyEnabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_FEATURES_ONE_COPY"] != "0"

    private static let featuresOneCopyKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_features_one_copy",
        inputNames: ["a0", "a1", "a2", "a3"],
        outputNames: ["out"],
        source: """
            const uint gid = thread_position_in_grid.x;
            constexpr uint groupsPerRow = H / VEC;
            uint R_rt = 1u;
            for (int d = 0; d < a0_ndim - 1; ++d) R_rt *= uint(a0_shape[d]);
            if (gid >= R_rt * groupsPerRow) return;
            const uint q = thread_position_in_grid.y, r = gid / groupsPerRow;
            const uint e = (gid % groupsPerRow) * uint(VEC);
            const device T* src = q == 0u ? a0 : q == 1u ? a1 : q == 2u ? a2 : a3;
            const int nd = q == 0u ? a0_ndim : q == 1u ? a1_ndim : q == 2u ? a2_ndim : a3_ndim;
            const auto sh = q == 0u ? a0_shape : q == 1u ? a1_shape : q == 2u ? a2_shape : a3_shape;
            const auto st = q == 0u ? a0_strides : q == 1u ? a1_strides : q == 2u ? a2_strides : a3_strides;
            int64_t off = int64_t(e) * st[nd - 1];
            uint rem = r;
            for (int d = nd - 2; d >= 0; d--) {
                const uint n = uint(sh[d]);
                off += int64_t(rem % n) * st[d];
                rem /= n;
            }
            device T* dst = out + (r * 4u + q) * uint(H) + e;
            if constexpr (VEC == 8) {
                if (st[nd - 1] == 1 && (reinterpret_cast<uint64_t>(src + off) & 15u) == 0u) {
                    *reinterpret_cast<device uint4*>(dst) = *reinterpret_cast<const device uint4*>(src + off);
                    return;
                }
            }
            #pragma unroll
            for (uint j = 0; j < uint(VEC); ++j) dst[j] = src[off + int64_t(j) * st[nd - 1]];
            """,
        ensureRowContiguous: false)

    /// Pre-builds the one-copy feature-pack PSO for `rows` rows (the template carries `R`): the
    /// first decode round packs the whole prompt's features, which otherwise compiles in a timed round.
    static func prewarmFeaturesOneCopy(rows: Int, width: Int) {
        guard featuresOneCopyEnabled, rows > 0, width > 0 else { return }
        let z = MLXArray.zeros([rows, width], dtype: .bfloat16)
        if let out = featuresOneCopy([z, z, z, z]) { eval(out) }
    }

    static func featuresOneCopy(_ rows: [MLXArray]) -> MLXArray? {
        guard rows.count == 4, let a = rows.first, a.ndim >= 1, a.ndim <= 4,
            rows.allSatisfy({ $0.shape == a.shape && $0.dtype == a.dtype })
        else { return nil }
        let h = a.dim(-1), r = a.size / max(h, 1)
        guard h > 0, r > 0, r * 4 * h < Int(Int32.max) else { return nil }
        let vec = a.itemSize == 2 && h % 8 == 0 ? 8 : 1
        let total = r * (h / vec)
        let outShape = Array(a.shape.dropLast()) + [4 * h]
        return featuresOneCopyKernel(
            rows,
            template: [("T", a.dtype), ("H", h), ("VEC", vec)],
            grid: ((total + 255) / 256 * 256, 4, 1), threadGroup: (256, 1, 1),
            outputShapes: [outShape], outputDTypes: [a.dtype])[0]
    }
}

extension Inkling2Model: CBv2RecurrentMTPForwardable {
    /// Decode, seed and serial verify steps: the row-exact `cbv2Forward` path.
    public func cbv2ForwardWithHidden(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        let (logits, captured) = cbv2ForwardCapturing(
            tokens, caches: caches, recurrentState: recurrentState, positionIds: positionIds,
            captureVisits: dsparkVisitSet)
        return (logits, dsparkFeatures(captured))
    }
}

extension Inkling2Model: CBv2RecurrentCaptureMTPForwardable {
    /// One verify window staging every position's conv state.
    public func cbv2ForwardWithHiddenCaptured(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        func forward() -> (logits: MLXArray, lastHidden: MLXArray) {
            let (logits, captured) = cbv2ForwardCapturing(
                tokens, caches: caches, recurrentState: recurrentState, positionIds: positionIds,
                captureVisits: dsparkVisitSet, capturesPositions: true)
            return (logits, dsparkFeatures(captured))
        }
        guard let binding = CBv2MTPVerificationRowLimit.current, let window = binding.window,
            let drafts = CBv2MTPVerificationDraftTokens.current?.array,
            let request = CBv2CertifiedTokenRequest.current, !request.isFulfilled,
            request.rows == drafts.size + 1, request.rows <= Self.certifiedRowLimit,
            request.greedy.allSatisfy({ $0 }), Inkling2CertifiedHead.currentLiveRows == nil,
            tokens.shape == [1, request.rows], drafts.dtype == .int32,
            window.candidates.count == drafts.size, (2 ... 3).contains(drafts.size),
            window.candidates.allSatisfy({ $0.dtype == .uint32 && $0.shape == [16] }),
            Inkling2LoopVeto.enabled, Inkling2RowSkip.enabled, Inkling2Kernels.fusedLayerActive,
            Inkling2Diagnostics.section == nil, Inkling2Diagnostics.routerIndices == nil,
            Inkling2Diagnostics.routerSelection == nil, type(of: lmHead) == Linear.self,
            lmHead.bias == nil, lmHead.weight.dtype == .bfloat16,
            lmHead.weight.shape == [request.vocabularySize, 2304]
        else { return forward() }
        let probe = Inkling2LoopVeto(
            window: window, original: binding.array, drafts: drafts, weight: lmHead.weight)
        return Inkling2LoopVeto.$current.withValue(probe) { forward() }
    }
}

/// One synchronous capture-verify graph. The two intermediate readouts may shorten
/// speculation. Only the final certified head supplies token values to the engine.
final class Inkling2LoopVeto: @unchecked Sendable {
    @TaskLocal static var current: Inkling2LoopVeto?
    private static let mode =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_LOOP_VETO"] ?? "1"
    static let observing = mode == "observe"
    static let enabled = (observing || mode == "1") && Inkling2RowSkip.enabled
        && Inkling2DSparkModel.topKRefine == 16
    private let window: CBv2MTPVerificationRowLimit.Window
    private let original, drafts, weight, sibling: MLXArray
    private var first: [MLXArray]?
    private var second: [MLXArray]?
    private var routes: [MLXArray] = []
    var reducedLimit: MLXArray? { window.effectiveLimit }

    init(window: CBv2MTPVerificationRowLimit.Window, original: MLXArray,
         drafts: MLXArray, weight: MLXArray) {
        self.window = window
        self.original = original
        self.drafts = drafts
        self.weight = weight
        self.sibling = Inkling2SiblingVerify.current ?? Inkling2SiblingVerify.zero
    }

    // One SIMD group per candidate, one threadgroup for the complete chain.
    // The two passes have separate immutable outputs. Invalid lists cannot veto.
    private static let kernel = MLXFast.metalKernel(
        name: "inkling2_loop_veto",
        inputNames: ["hidden", "bank", "drafts", "c0", "c1", "c2", "original",
                     "previous", "priorGap", "sibling"],
        outputNames: ["nextLimit", "gap"],
        source: """
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const int old = previous[0];
        const int rows = OBSERVE ? original[0] : old;
        if (sibling[0] != 0 || rows < 2 || rows > K + 1) {
            if (tid == 0u) nextLimit[0] = old;
            if (tid < uint(K)) gap[tid] = -INFINITY;
            return;
        }
        threadgroup float scores[K][16];
        threadgroup float margins[K];
        for (int j = 0; j < K; ++j) {
            const uint id = j == 0 ? c0[sg] : (j == 1 ? c1[sg] : c2[sg]);
            float acc = 0.0f;
            if (j + 1 < rows && id < uint(bank_shape[0])) {
                const device bfloat4* w = (const device bfloat4*)(bank + size_t(id) * 2304u);
                const device bfloat4* h = (const device bfloat4*)(hidden + j * 2304);
                for (uint col = lane; col < 576u; col += 32u)
                    acc += dot(float4(w[col]), float4(h[col]));
                acc = simd_sum(acc);
            } else {
                acc = -INFINITY;
            }
            if (lane == 0u) scores[j][sg] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < uint(K)) {
            const uint i = lane & 15u;
            const uint id = sg == 0u ? c0[i] : (sg == 1u ? c1[i] : c2[i]);
            const float s = scores[sg][i];
            const bool match = id == uint(drafts[sg]);
            const float own = simd_max(match ? s : -INFINITY);
            const float alt = simd_max(match ? -INFINITY : s);
            const bool valid = simd_all((as_type<uint>(s) & 0x7f800000u) != 0x7f800000u);
            const bool complete = valid && simd_any(match) && simd_any(!match);
            if (lane == 0u) {
                const float delta = complete ? alt - own : -INFINITY;
                margins[sg] = delta;
                gap[sg] = delta;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            int keep = old;
            bool valid = true;
            for (int j = 0; j + 1 < old && j < K; ++j) {
                const float d = margins[j];
                valid = valid && (as_type<uint>(d) & 0x7f800000u) != 0x7f800000u;
                bool veto = d >= EARLY;
                if constexpr (LATE) {
                    const float p = priorGap[j];
                    valid = valid && (as_type<uint>(p) & 0x7f800000u) != 0x7f800000u;
                    veto = p >= SUPPORT && d >= LATE_MIN;
                }
                if (veto) keep = min(keep, j + 1);
            }
            nextLimit[0] = valid ? keep : old;
        }
        """)

    // Raw logit margins. Calibration uses the same two tests in observation mode.
    private static func threshold(_ key: String, _ fallback: Int) -> Int {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_VETO_" + key],
            let n = Int(raw), (1 ... 64).contains(n)
        else { return fallback }
        return n
    }
    private static let launches: [MLXFast.MLXFastKernel.Launch] = (0 ..< 4).map { index in
        let depth = index / 2 + 2
        let template: [(String, any KernelTemplateArg)] = [
            ("K", depth), ("LATE", index % 2 != 0), ("OBSERVE", observing),
            ("EARLY", threshold("EARLY", 6)), ("LATE_MIN", threshold("LATE", 3)),
            ("SUPPORT", threshold("SUPPORT", 1)),
        ]
        return kernel.prepare(
            template: template,
            grid: (512, 1, 1), threadGroup: (512, 1, 1),
            outputShapes: [[1], [depth]], outputDTypes: [.int32, .float32])
    }

    static func prewarm(target: Inkling2Model) {
        let weight = target.lmHead.weight
        guard enabled, Inkling2Kernels.fusedLayerActive, weight.dtype == .bfloat16, weight.ndim == 2,
            weight.dim(1) == 2304, weight.dim(0) >= 16 else { return }
        let ids = MLXArray((0 ..< 16).map { UInt32($0) })
        let zero = Inkling2SiblingVerify.zero
        for k in 2 ... 3 {
            let partial = MLXArray.zeros([1, k + 1, 2304], dtype: .bfloat16)
            let h = Inkling2RowExact.$active.withValue(true) {
                target.model.finalNorm(
                    blocks: [partial, partial, partial], hidden: partial, dtype: .bfloat16)
            }
            let d = MLXArray(Array(repeating: Int32(0), count: k))
            let limit = k == 2 ? Inkling2RowSkip.three : Inkling2RowSkip.four
            let args = [h, weight, d, ids, ids, ids, limit]
            let a = launches[2 * (k - 2)](args + [limit, Inkling2RowSkip.one, zero])
            let b = launches[2 * (k - 2) + 1](args + [a[0], a[1], zero])
            eval(b)
        }
    }

    func assess(_ hidden: MLXArray) -> MLXArray {
        let ids = window.candidates
        let index = (ids.count - 2) * 2 + (first == nil ? 0 : 1)
        let out = Self.launches[index]([
            hidden, weight, drafts, ids[0], ids[1], ids.count == 3 ? ids[2] : ids[1],
            original, first?[0] ?? original, first?[1] ?? Inkling2RowSkip.one, sibling,
        ])
        if first == nil { first = out } else { second = out }
        if Self.observing { return original }
        window.effectiveLimit = out[0]
        return out[0]
    }

    func captureRoutes(_ indices: MLXArray) {
        if first != nil { routes.append(indices) }
    }

    func finishObservation() {
        guard Self.observing, let first, let second, routes.count == 30,
            routes.allSatisfy({ $0.size == (drafts.size + 1) * 8 && $0.dtype == .uint32 })
        else { return }
        // Use the normal acceptance fence. Neither the active path nor the
        // observer calls item(), eval() or asArray() in a verification round.
        let header = [original, first[0], second[0],
                      first[1].view(dtype: .int32), second[1].view(dtype: .int32)]
        let ids = routes.map { $0.reshaped(-1).view(dtype: .int32) }
        window.observation = concatenated(header + ids, axis: 0)
    }
}

extension Inkling2Model: CBv2RecurrentPrefillHiddenForwardable {
    /// Prompt chunks: the same trunk as `cbv2RecurrentPrefill`, keeping every
    /// row's features and projecting only the last row.
    public func cbv2ForwardWithHiddenForPrefill(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        requirement: CBv2PrefillRequirement
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        // The same prefill step as cbv2RecurrentPrefill, so drafting never changes the prompt's bits.
        let (hidden, captured) = Inkling2PrefillStep.$active.withValue(true) {
            cbv2Hidden(
                tokens, inputEmbedding: nil, cache: caches, recurrentState: recurrentState,
                positionIds: positionIds, capture: dsparkVisitSet)
        }
        Inkling2Diagnostics.stepHook?("prefill-built", tokens.dim(1))
        let last = hidden[0..., (hidden.dim(1) - 1)..., 0...]
        let features = dsparkFeatures(captured)
        switch requirement {
        case .evaluationOnly: return (last[0..., 0..., 0 ..< 1], features)
        case .lastPositionLogits: return (logits(last), features)
        }
    }
}

/// Media requests run this target's ordinary recurrent token and embedding
/// forwards for their whole lifetime (target-only: no drafts, verify, carry
/// or assistant state) while text requests keep drafting in the same batch.
/// Exact because Inkling 2 decode is row-exact (`Inkling2RowExact`: decode
/// steps and verify windows of at most 16 positions, so a row never depends
/// on the other rows of its forward) and its prompt chunks run the same
/// prefill step either way (`Inkling2PrefillStep`).
extension Inkling2Model: CBv2RecurrentMTPRequestScopedMediaFallback {}

extension Inkling2Model: CBv2MTPPolicyTopTwoProviding {
    public func cbv2MTPTopTwo(_ logits: MLXArray) -> (ids: MLXArray, values: MLXArray) {
        cbv2TopTwoRows(logits)
    }
}

extension Inkling2DSparkDrafter {
    /// The checkpoint's drafter (`mtp.safetensors` beside `config.json`)
    /// bound to its loaded target. Verification is the target's row-exact
    /// window (decode steps and windows of at most 16 positions).
    public static func load(directory: URL, target: Inkling2Model) throws
        -> Inkling2DSparkDrafter
    {
        let model = try Inkling2DSparkModel.load(directory: directory)
        guard model.configuration.targetLayerIds == target.dsparkVisits,
            model.configuration.hiddenSize == target.configuration.text.hiddenSize
        else {
            throw Inkling2DSparkError.target("drafter and target layer visits or width differ")
        }
        let drafter = Inkling2DSparkDrafter(
            model: model, target: target,
            requiredVerificationMode: Inkling2DSparkDrafter.servingVerificationMode,
            commitsAcceptedPrefixPerRow: true)
        model.prepareShortlistTouch(head: drafter.head)
        if CBv2PrewarmAll.enabled { model.prewarmShortlistTouch() }
        return drafter
    }
}

extension Inkling2DSparkDrafter {
    /// The verification mode a loaded serving drafter requires
    /// (`Inkling2DSparkCBv2.load`): Inkling 2 verify windows are row-exact,
    /// so every window position computes a one-token decode step's logits.
    /// `CBv2MTPConfig.requiring(_:)` with it gives the configuration the
    /// round driver runs.
    public static let servingVerificationMode: CBv2MTPVerificationMode = .rectangularExact
}
