public enum MLXFastConstants {
    // inkling2-mini-mlx-v1 track identity (`inkling2-mini-mlx-v1`).
    //
    // Target: `thinkingmachines/Inkling-2-Mini` @
    // `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, pinned file by file in
    // `fixtures/inkling2-weights.sha256`.
    //
    // Native looped MoE tower (24 physical layers, 48 visits, 8 full + 40 SWA
    // attention slots, 4-tap causal convolutions, NVFP4 layers 0-19 + MXFP8
    // layers 20-23 + BF16 attention/shared) with inline DSpark/MTP block
    // drafter (`mtp.safetensors`, 3-layer `rnn_hidden` Markov head,
    // `block_size=8`, up to 7 draft tokens, `target_layer_ids=[5,23,41,48]`).
    public static let pendingOrganizerSentinel = "INKLING2-MLX-PENDING-ORGANIZER"
    public static let referenceModelRepository = "thinkingmachines/Inkling-2-Mini"
    public static let referenceModelRevision = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
    public static let referenceModelName = "inkling2-mini-target"
    public static let defaultReferencePath = "reference_weights/inkling2-mini-target"
    public static let defaultWeightsPath = "weights"
    public static let defaultGoldenPath = "correctness_golden.json"
    public static let defaultScorePath = "score.json"
    public static let defaultLocalIterateScorePath = "score.local-iterate.json"

    // Model identity every golden must declare in its `model_type` key.
    public static let requiredGoldenModelType = "inkling2_loop"

    // Frozen geometry of the target tower (`fixtures/inkling2_mini_config.json`).
    public static let vocabSize = 201_024
    public static let hiddenSize = 2_304
    public static let numHiddenLayers = 24

    public static let correctnessPromptTokens = 512
    public static let correctnessSteps = 64
    public static let correctnessTopLogits = 8
    public static let correctnessLogitTieTolerance = 1e-6
    public static let correctnessMaxAnchorContextTokens = 1_024
    public static let correctnessMaxFreeRunSteps = 256
    public static let correctnessMaxBehaviorPromptTokens = 2_048
    public static let correctnessMaxBehaviorSteps = 128
    public static let correctnessGPQACaseCount = 9
    public static let correctnessGPQAMaxNewTokens = 128
    public static let semanticGPQACaseCount = 9
    public static let semanticGPQAMaxNewTokens = 128
    public static let semanticGPQAMinPassCount = 7

    public static let benchmarkPrefillPromptTokens = 512
    public static let benchmarkDecodeSteps = 128
    public static let localIterateBenchmarkDecodeSteps = benchmarkDecodeSteps
    public static let localSubmitBenchmarkDecodeSteps = 1023
    public static let localSubmitBenchmarkRepeats = 1
    public static let benchmarkDecodeSeedTokens = 512
    public static let benchmarkPrefillWarmupRuns = 0
    public static let benchmarkPrefillTimedRuns = 1

    public static let prefillBandUpTolerance = 0.03
    public static let prefillBandDownTolerance = 0.03
    public static let decodeBandUpTolerance = 0.01
    public static let decodeBandDownTolerance = 0.025

    // Local-mode placeholder estimates until M5 Max 128 GB calibration pins live values.
    public static let officialBaselinePrefillSecondsPerToken = 0.0003276219582519531
    public static let officialBaselineDecodeSecondsPerToken = 0.012374741210937498
    public static let scorePrefillWeight = 0.25
    public static let scoreDecodeWeight = 0.75
    public static let scorePrefillSpeedupFloor = 0.95
    public static let scoreDecodeSpeedupFloor = 0.95

    // Pinned checkpoint totals ~20.19 GB (19.53 GB model + 635.8 MB mtp.safetensors).
    public static let defaultMaxTransformedWeightsBytes = 24 * 1024 * 1024 * 1024
    public static let defaultMaxSubmissionSourceBytes = 256 * 1024 * 1024
    public static let publicDiagnosticSignificantFigures = 2
    public static let freeRunMaxConfiguredTotalTokens = 1_536
}
