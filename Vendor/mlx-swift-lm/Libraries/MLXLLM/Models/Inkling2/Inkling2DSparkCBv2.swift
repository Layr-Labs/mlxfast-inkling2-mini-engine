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

    func dsparkFeatures(_ captured: Inkling2CapturedHidden, forVerification: Bool = false) -> MLXArray {
        let rows = dsparkVisits.map { visit in
            guard let row = captured[visit] else {
                preconditionFailure("Inkling2 DSpark: visit \(visit) was not captured")
            }
            return row
        }
        if forVerification, let packed = Inkling2DSparkFeaturePacking.pack(rows) { return packed }
        return concatenated(rows, axis: -1)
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
        let (logits, captured) = cbv2ForwardCapturing(
            tokens, caches: caches, recurrentState: recurrentState, positionIds: positionIds,
            captureVisits: dsparkVisitSet, capturesPositions: true)
        return (logits, dsparkFeatures(captured, forVerification: true))
    }
}

private enum Inkling2DSparkFeaturePacking {
    static let enabled = (ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_FUSED_FEATURE_COPY"] ?? "1") == "1"

    static func pack(_ rows: [MLXArray]) -> MLXArray? {
        guard enabled, rows.count == 4, Device.defaultDevice().deviceType == .gpu,
            rows.allSatisfy({ $0.shape == [1, 3, 2304] && $0.dtype == .bfloat16 })
        else { return nil }
        return launch(rows)[0]
    }

    private static let launch = MLXFast.metalKernel(
        name: "inkling2_dspark_pack_verify_features",
        inputNames: ["c0", "c1", "c2", "c3"], outputNames: ["packed"],
        source: #"""
constexpr uint channelVectors = 2304 / 4;
const uint i = thread_position_in_grid.x;
const uint segment = i / channelVectors;
const uint token = segment / 4;
const uint part = segment % 4;
const uint channel = (i % channelVectors) * 4;
const device T* source;
int64_t rowStride, channelStride;
switch (part) {
    case 0: source = c0; rowStride = c0_strides[1]; channelStride = c0_strides[2]; break;
    case 1: source = c1; rowStride = c1_strides[1]; channelStride = c1_strides[2]; break;
    case 2: source = c2; rowStride = c2_strides[1]; channelStride = c2_strides[2]; break;
    default: source = c3; rowStride = c3_strides[1]; channelStride = c3_strides[2]; break;
}
const device ushort* bits = reinterpret_cast<const device ushort*>(source)
    + int64_t(token) * rowStride + int64_t(channel) * channelStride;
device ushort4* dst = reinterpret_cast<device ushort4*>(packed) + i;
*dst = ushort4(bits[0], bits[channelStride], bits[2 * channelStride], bits[3 * channelStride]);
"""#,
        ensureRowContiguous: false
    ).prepare(
        template: [("T", DType.bfloat16)],
        grid: (3 * 2304, 1, 1), threadGroup: (64, 1, 1),
        outputShapes: [[1, 3, 4 * 2304]], outputDTypes: [.bfloat16])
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
        return Inkling2DSparkDrafter(
            model: model, target: target,
            requiredVerificationMode: Inkling2DSparkDrafter.servingVerificationMode,
            commitsAcceptedPrefixPerRow: true)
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
