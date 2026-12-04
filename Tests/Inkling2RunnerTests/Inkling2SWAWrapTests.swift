import Foundation
import MLX
@testable import MLXLLM
@testable import MLXLMCommon
import MLXNN
import MLXRunners
import Testing

/// Non-editable long-context SWA (`sliding_window_size = 1024`) and relative
/// position (`rel_extent = 1024`) boundary/wrap unit test suite (`M4`).
///
/// Ranked prompts use `512 + 128 = 640` tokens, which stay below the 1024-token
/// sliding window. This suite lives outside `editablePaths` and exercises
/// sequences at and past position 1024 (`1023 -> 1024 -> 1025 -> 1032`) as an
/// organizer/dev unit test suite; it is NOT invoked automatically on submissions
/// inside `.github/workflows/benchmark.yml`.
@Suite("Inkling2 SWA 1024 & rel_extent 1024 boundary guard")
struct Inkling2SWAWrapTests {

    private static let repositoryRoot = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()

    private func decodeTinyConfig(localLayerIds: [Int]) throws -> Inkling2Configuration {
        let json: [String: Any] = [
            "model_type": "inkling2_loop",
            "text_config": [
                "model_type": "inkling2_loop_text",
                "hidden_size": 32,
                "num_hidden_layers": 2,
                "vocab_size": 64,
                "unpadded_vocab_size": 64,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "d_rel": 4,
                "rel_extent": 1024,
                "log_scaling_n_floor": 128,
                "log_scaling_alpha": 0.1,
                "rms_norm_eps": 1e-6,
                "qk_l2_clip_threshold": 6.0,
                "rel_l2_clip_threshold": 6.0,
                "local_layer_ids": localLayerIds,
                "sconv_kernel_size": 2,
                "final_logit_softcapping": 30.0,
                "sliding_window_size": 1024,
                "n_layers_per_attn_res_block": 1,
                "n_routed_experts": 2,
                "num_experts_per_tok": 1,
                "intermediate_size": 16,
                "mlp_gate_softcap": 30.0,
                "mlp_up_softcap": 30.0,
                "route_scale": 1.0,
                "loop_config": [
                    "core_start": 1,
                    "core_end": 2,
                    "num_passes": 1,
                    "gate_rank": 4,
                ],
            ],
        ]
        let data = try JSONSerialization.data(withJSONObject: json)
        return try JSONDecoder().decode(Inkling2Configuration.self, from: data)
    }

    @Test("Pinned Inkling 2 Mini config pins sliding_window_size = 1024 and rel_extent = 1024")
    func pinnedConfigWindowGeometry() throws {
        let configURL = Self.repositoryRoot.appendingPathComponent("fixtures/inkling2_mini_config.json")
        let data = try Data(contentsOf: configURL)
        let config = try JSONDecoder().decode(Inkling2Configuration.self, from: data)
        #expect(config.text.slidingWindow == 1024)
        #expect(config.text.relativeExtent == 1024)
        #expect(!config.text.localLayerIds.isEmpty)

        let kinds = config.text.cbv2LayerKinds
        #expect(kinds.count == config.text.slotLayers.count)
        let slidingKinds = kinds.filter { kind in
            if case .slidingWindow(1024) = kind.attention { return true }
            return false
        }
        let fullKinds = kinds.filter { kind in
            if case .full = kind.attention { return true }
            return false
        }
        #expect(!slidingKinds.isEmpty)
        #expect(!fullKinds.isEmpty)
        #expect(slidingKinds.count + fullKinds.count == kinds.count)
    }

    @Test("Sliding-window layers strictly mask tokens at distance >= 1024 while staying finite past wrap")
    func slidingWindowEnforces1024BoundaryPastWrap() throws {
        MLXRandom.seed(42)
        let config = try decodeTinyConfig(localLayerIds: [0, 1])
        let model = Inkling2Model(config)
        eval(model.parameters())

        let seqLen = 1032 // > 1024: positions 1024..1031 cross and wrap past sliding_window_size=1024
        let baseTokens = (0 ..< seqLen).map { Int32(($0 * 7 + 3) % 64) }
        var perturbedTokens = baseTokens
        perturbedTokens[0] = (baseTokens[0] + 17) % 64

        // Full-model forward across the 1024 wrap boundary must stay finite.
        let baseLogits = model.forwardNoCache(MLXArray(baseTokens).reshaped(1, seqLen)).logits
        eval(baseLogits)
        let boundarySlice = baseLogits[0, 1023 ..< seqLen, 0...]
        let isFinite = (.!isNaN(boundarySlice) .&& .!isInf(boundarySlice)).all().item(Bool.self)
        #expect(isFinite, "logits across sliding_window_size=1024 wrap must be finite")

        // Single sliding-window visit (layer 0, sliding_window_size=1024, conv_kernel_size=2):
        //   - position 1023 is inside the 1024 window (distance 1023) -> sees token 0
        //   - position 1026 is strictly past window + conv (distance 1026 >= 1024 + 1) -> zero influence
        let state = Inkling2FullSequenceState(length: seqLen)
        let baseEmb = model.model.embed(MLXArray(baseTokens).reshaped(1, seqLen))
        let perturbedEmb = model.model.embed(MLXArray(perturbedTokens).reshaped(1, seqLen))
        let baseVisit0 = model.model.runVisit(0, hidden: baseEmb, blocks: [baseEmb], messages: nil, state: state)
        let perturbedVisit0 = model.model.runVisit(
            0, hidden: perturbedEmb, blocks: [perturbedEmb], messages: nil, state: state)
        eval(baseVisit0, perturbedVisit0)

        let insideWindowDiff = abs(baseVisit0[0, 1023, 0...] - perturbedVisit0[0, 1023, 0...]).max().item(Float.self)
        #expect(insideWindowDiff > 0, "position 1023 must still attend to token 0 inside sliding_window_size=1024")

        let outsideWindowDiff = abs(baseVisit0[0, 1026, 0...] - perturbedVisit0[0, 1026, 0...]).max().item(Float.self)
        #expect(
            outsideWindowDiff == 0,
            "sliding_window_size=1024 failed to mask token 0 at position 1026 on layer 0: maxAbsDiff=\(outsideWindowDiff)"
        )
    }

    @Test("Sliding-window attention exact boundary: distance == 1023 attended, distance == 1024 strictly masked")
    func slidingWindowExactOffByOneBoundary() throws {
        // Directly tests the attention window predicate (`distance < window` vs off-by-one `distance <= window`)
        // without short-convolution smearing: query at pos 1024 attending to keys 0..<1025 with window = 1024.
        //   - key 0 has distance = 1024 (== window) -> MUST be masked (-inf, exact 0.0 weight)
        //   - key 1 has distance = 1023 (== window - 1) -> MUST be attended (exact 1 / (1024 + 1) weight)
        let window = 1024
        let t = window + 1 // 1025 keys: positions 0..1024
        let heads = 2
        let kvHeads = 1
        let headDim = 16
        let dRel = 4

        let queries = MLXArray.zeros([1, heads, 1, headDim], dtype: .float32)
        let keys = MLXArray.zeros([1, kvHeads, t, headDim], dtype: .float32)
        var valData = [Float](repeating: 0.0, count: t * headDim)
        valData[0 * headDim + 0] = 10.0 // channel 0 marks key 0 (distance == 1024, MUST be masked)
        valData[1 * headDim + 1] = 10.0 // channel 1 marks key 1 (distance == 1023, MUST be attended)
        let values = MLXArray(valData, [1, kvHeads, t, headDim])
        let zeroBias = MLXArray.zeros([1, heads, 1, window], dtype: .float32)
        let relStates = MLXArray.zeros([1, 1, heads, dRel], dtype: .float32)
        let relProj = MLXArray.zeros([dRel, window], dtype: .float32)
        let sinks = MLXArray.zeros([1, heads, 1], dtype: .float32)
        let positions = MLXArray([Int32(window)]).reshaped(1, 1) // query at pos 1024
        let keyPositions = MLXArray((0 ..< t).map { Int32($0) })

        let inputs = Inkling2AttentionInputs(
            queries: queries, keys: keys, values: values,
            relativeLogits: zeroBias, relativeStates: relStates, relativeProjection: relProj,
            sinks: sinks, positions: positions, window: window, scale: 0.25)

        let out = Inkling2ReferenceAttention.attend(
            inputs, keys: keys, values: values, keyPositions: keyPositions)
        eval(out)

        // Exact softmax with 1024 allowed keys (positions 1..1024) + 1 sink = 1025 equal terms:
        //   channel 0 (key 0, distance == 1024): exact 0.0 (an off-by-one <= window leaks ~10/1026 = 0.00975)
        //   channel 1 (key 1, distance == 1023): exact 10 / 1025
        let ch0 = out[0, 0, 0].item(Float.self)
        let ch1 = out[0, 0, 1].item(Float.self)
        let expectedCh1 = Float(10.0) / Float(window + 1)
        #expect(
            abs(ch0) < 1e-6,
            "sliding_window_size=1024 off-by-one leak at exact distance == 1024: got \(ch0), want 0.0"
        )
        #expect(
            abs(ch1 - expectedCh1) < 1e-4,
            "sliding_window_size=1024 dropped exact distance == 1023: got \(ch1), want \(expectedCh1)"
        )
    }

    @Test("Full-attention layers with rel_extent = 1024 stay finite and attend beyond 1024")
    func fullAttentionWithRelExtent1024StaysFinitePast1024() throws {
        MLXRandom.seed(99)
        let config = try decodeTinyConfig(localLayerIds: [])
        let model = Inkling2Model(config)
        eval(model.parameters())

        let seqLen = 1032
        let baseTokens = (0 ..< seqLen).map { Int32(($0 * 5 + 1) % 64) }
        var perturbedTokens = baseTokens
        perturbedTokens[0] = (baseTokens[0] + 29) % 64

        let baseLogits = model.forwardNoCache(MLXArray(baseTokens).reshaped(1, seqLen)).logits
        let perturbedLogits = model.forwardNoCache(MLXArray(perturbedTokens).reshaped(1, seqLen)).logits
        eval(baseLogits, perturbedLogits)

        let boundarySlice = baseLogits[0, 1023 ..< seqLen, 0...]
        let isFinite = (.!isNaN(boundarySlice) .&& .!isInf(boundarySlice)).all().item(Bool.self)
        #expect(isFinite, "full-attention logits with rel_extent=1024 must stay finite past 1024")

        // Full attention MUST still see token 0 at position 1031 (clamped rel_extent=1024, not dropped).
        let tailBase = baseLogits[0, seqLen - 1, 0...]
        let tailPerturbed = perturbedLogits[0, seqLen - 1, 0...]
        let maxDiff = abs(tailBase - tailPerturbed).max().item(Float.self)
        #expect(
            maxDiff > 0,
            "full-attention layer with rel_extent=1024 unexpectedly dropped token 0 at position \(seqLen - 1)"
        )
    }

    @Test("rel_extent = 1024 applies bias strictly for distance < 1024 and exact zero bias for distance >= 1024")
    func relExtent1024ZeroesBiasBeyondExtent() throws {
        let extent = 1024
        let t = 1032 // query at position 1031 sees distances 1031..0 (8 keys strictly >= 1024)
        let heads = 2
        let kvHeads = 1
        let headDim = 16
        let dRel = 4

        MLXRandom.seed(123)
        let queries = MLXArray.zeros([1, heads, 1, headDim], dtype: .float32)
        let keys = MLXArray.zeros([1, kvHeads, t, headDim], dtype: .float32)
        // Put distinct values on out-of-band keys (0..<8, distance >= 1024) vs in-band boundary key (8, distance 1023)
        var valData = [Float](repeating: 0.0, count: t * headDim)
        for pos in 0 ..< 8 {
            valData[pos * headDim] = 10.0 // channel 0 marks distance >= 1024 keys
        }
        valData[8 * headDim + 1] = 10.0 // channel 1 marks distance == 1023 key (last in-band key)
        let values = MLXArray(valData, [1, kvHeads, t, headDim])
        let sinks = MLXArray.zeros([1, heads, 1], dtype: .float32)
        let positions = MLXArray([Int32(t - 1)]).reshaped(1, 1)
        let keyPositions = MLXArray((0 ..< t).map { Int32($0) })
        let relStates = MLXArray.zeros([1, 1, heads, dRel], dtype: .float32)
        let relProj = MLXArray.zeros([dRel, extent], dtype: .float32)

        // Base bias = 0 everywhere; perturbed bias = +6.0 ONLY at distance 1023 (index extent - 1).
        // If distance >= 1024 erroneously clamped to index 1023 instead of 0.0 bias, keys 0..<8
        // would receive +6.0 bias too and channel 0 would jump sharply instead of shrinking!
        let zeroBias = MLXArray.zeros([1, heads, 1, extent], dtype: .float32)
        var boundaryBiasArr = [Float](repeating: 0.0, count: heads * extent)
        for h in 0 ..< heads {
            boundaryBiasArr[h * extent + (extent - 1)] = 6.0
        }
        let boundaryBias = MLXArray(boundaryBiasArr, [1, heads, 1, extent])

        let baseInputs = Inkling2AttentionInputs(
            queries: queries, keys: keys, values: values,
            relativeLogits: zeroBias, relativeStates: relStates, relativeProjection: relProj,
            sinks: sinks, positions: positions, window: nil, scale: 0.25)
        let biasedInputs = Inkling2AttentionInputs(
            queries: queries, keys: keys, values: values,
            relativeLogits: boundaryBias, relativeStates: relStates, relativeProjection: relProj,
            sinks: sinks, positions: positions, window: nil, scale: 0.25)

        let baseOut = Inkling2ReferenceAttention.attend(
            baseInputs, keys: keys, values: values, keyPositions: keyPositions)
        let biasedOut = Inkling2ReferenceAttention.attend(
            biasedInputs, keys: keys, values: values, keyPositions: keyPositions)
        eval(baseOut, biasedOut)

        // Exact analytical softmax expectations (zero Q*K, zero sink, T=1032 keys + 1 sink = 1033 terms):
        // - Base: every key & sink has weight 1 / 1033.
        //   channel 0 (8 out-of-band keys * 10) = 80 / 1033
        //   channel 1 (1 boundary key * 10)     = 10 / 1033
        // - Biased (+6.0 at distance 1023 ONLY, exact 0.0 for distance >= 1024):
        //   denom = 1032 + exp(6)
        //   channel 0 = 80 / (1032 + exp(6))
        //   channel 1 = 10 * exp(6) / (1032 + exp(6))
        let exp6 = exp(Float(6.0))
        let expectedBaseCh0 = Float(80.0) / Float(t + 1)
        let expectedBiasedCh0 = Float(80.0) / (Float(t) + exp6)
        let expectedBiasedCh1 = Float(10.0) * exp6 / (Float(t) + exp6)

        let gotBaseCh0 = baseOut[0, 0, 0].item(Float.self)
        let gotBiasedCh0 = biasedOut[0, 0, 0].item(Float.self)
        let gotBiasedCh1 = biasedOut[0, 0, 1].item(Float.self)

        #expect(abs(gotBaseCh0 - expectedBaseCh0) < 1e-4, "base channel 0 mismatch: got \(gotBaseCh0), want \(expectedBaseCh0)")
        #expect(
            abs(gotBiasedCh0 - expectedBiasedCh0) < 1e-4,
            "distance >= 1024 leaked boundary bias instead of exact 0.0: got \(gotBiasedCh0), want \(expectedBiasedCh0)"
        )
        #expect(
            abs(gotBiasedCh1 - expectedBiasedCh1) < 1e-4,
            "distance == 1023 failed to apply rel_extent bias: got \(gotBiasedCh1), want \(expectedBiasedCh1)"
        )
    }

    @Test("CBv2 paged-KV engine past 1024 tokens matches forwardNoCache greedy tokens")
    func cbv2PagedKVSWAWrapMatchesForwardNoCachePast1024() async throws {
        MLXRandom.seed(77)
        let json: [String: Any] = [
            "model_type": "inkling2_loop",
            "text_config": [
                "model_type": "inkling2_loop_text",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "vocab_size": 64,
                "unpadded_vocab_size": 64,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 64,
                "d_rel": 4,
                "rel_extent": 1024,
                "log_scaling_n_floor": 128,
                "log_scaling_alpha": 0.1,
                "rms_norm_eps": 1e-6,
                "qk_l2_clip_threshold": 6.0,
                "rel_l2_clip_threshold": 6.0,
                "local_layer_ids": [0],
                "sconv_kernel_size": 2,
                "final_logit_softcapping": 30.0,
                "sliding_window_size": 1024,
                "n_layers_per_attn_res_block": 1,
                "n_routed_experts": 2,
                "num_experts_per_tok": 1,
                "intermediate_size": 16,
                "mlp_gate_softcap": 30.0,
                "mlp_up_softcap": 30.0,
                "route_scale": 1.0,
                "loop_config": [
                    "core_start": 1,
                    "core_end": 2,
                    "num_passes": 1,
                    "gate_rank": 4,
                ],
            ],
        ]
        let config = try JSONDecoder().decode(
            Inkling2Configuration.self, from: JSONSerialization.data(withJSONObject: json))
        let model = Inkling2Model(config)
        eval(model.parameters())

        let promptLen = 1028 // strictly past sliding_window_size = 1024 & rel_extent = 1024
        let decodeSteps = 4
        let prompt = (0 ..< promptLen).map { ($0 * 11 + 5) % 64 }

        // Reference greedy trajectory via forwardNoCache
        var refTokens = prompt.map(Int32.init)
        var refGenerated: [Int] = []
        for _ in 0 ..< decodeSteps {
            let logits = model.forwardNoCache(MLXArray(refTokens).reshaped(1, refTokens.count)).logits
            let nextTok = argMax(logits[0, refTokens.count - 1, 0...]).item(Int.self)
            refGenerated.append(nextTok)
            refTokens.append(Int32(nextTok))
        }

        // CBv2 paged-KV trajectory through EngineV2 + PagedKVBackend
        let kinds = model.cbv2LayerKinds
        let dtypes = Array(repeating: DType.float32, count: kinds.count)
        let paged = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 64 << 20, dtype: .float32, maxPrefillChunk: 256,
                nominalMaxSequenceLength: 1056, segmentSizeBytes: 1 << 20, layerDTypes: dtypes))
        let storage = paged.makeLayerCaches()
        let caches = model.newCacheV2 { index, _ in storage[index] }
        let engine = EngineV2(
            model: CBv2SteppableLanguageModelAdapter(model), layerKinds: kinds, backend: paged,
            cacheProvider: CBv2LayerCacheBank(caches: caches), sampler: CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: 1, maxBatchedTokensPerStep: 256,
                prefillChunkSize: 256, maxWaiting: 2, enablePrefixCache: false),
            admissionConfig: .init(watermarkFraction: 0))

        let stream = try engine.submit(
            .init(
                id: .init(1), promptTokens: prompt, sampling: .init(temperature: 0),
                maxTokens: decodeSteps, prefixCacheEnabled: false))
        var cbv2Generated: [Int] = []
        for await event in stream {
            if case .delta(_, let tokens, _) = event {
                cbv2Generated.append(contentsOf: tokens)
            }
        }
        await engine.shutdown()
        #expect(paged.bytesInUse == 0, "CBv2 paged-KV leaked pages after >1024-token wrap")
        #expect(
            cbv2Generated == refGenerated,
            "CBv2 paged-KV >1024 wrap diverged from forwardNoCache: cbv2=\(cbv2Generated), ref=\(refGenerated)"
        )
    }
}
