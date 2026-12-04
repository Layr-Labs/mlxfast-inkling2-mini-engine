// SPDX-License-Identifier: Apache-2.0
//
// MLXRunners — Inkling 2 Mini (`inkling2_loop`, `inkling2_loop_text`).
//
// Native looped MoE tower (24 physical layers, 48 visits, 8 full + 40 sliding
// attention slots, 4-tap causal convolutions, NVFP4 layers 0-19 + MXFP8 layers
// 20-23 + BF16 shared projections) backed by Dark Bloom's native `Inkling2Model`
// and inline DSpark/MTP block drafter (`mtp.safetensors`, 3-layer `rnn_hidden`
// Markov head, block_size=8, up to 7 drafts, target_layer_ids=[5,23,41,48]).

import CryptoKit
import Foundation
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Tokenizers

private enum Inkling2TokenizerLoader {
    static let shared: any TokenizerLoader = #huggingFaceTokenizerLoader()
}

public final class Inkling2Runner: Runner, @unchecked Sendable {

    public static let modelTypes = ["inkling2_loop", "inkling2_loop_text"]

    /// DSpark block_size = 8 -> anchor + up to 7 draft tokens per round.
    public static let maximumDrafterTokens = 7

    /// Default speculative batch width matching Dark Bloom's Inkling 2 profile.
    public static let speculativeRows = 8

    /// Default prompt chunk grid matching Dark Bloom's Inkling 2 profile.
    public static let defaultPrefillChunkAlignment = 2048

    public static let manifest = RunnerManifest(
        runnerID: "layr/inkling2-mini",
        modelTypes: modelTypes,
        engine: CBv2ModelCapabilities(
            supportsPrefixReuse: false,
            supportsRecurrentCheckpointReuse: true,
            supportsPagedKV: true,
            requiresNativePagedKV: true,
            supportsCompiledDecode: false,
            supportsPackedPrefill: false,
            supportsMTP: true,
            supportsCompactRecurrentMTPReplay: false,
            alignsRecurrentCheckpointsToPrefillChunks: true,
            requiresFixedPrefillChunkGrid: true),
        kvBackends: [.paged],
        decoders: [
            DecoderDeclaration(
                mode: DecoderID.serial.rawValue,
                drafter: .none,
                state: .stateless,
                depth: nil),
            DecoderDeclaration(
                mode: DecoderID.mtp.rawValue,
                drafter: .embeddedHead,
                state: .requestStateful,
                depth: 1 ... min(maximumDrafterTokens, CBv2MTPConfig.testedMaxDraftTokens)),
        ],
        regimes: [
            RegimeDeclaration(batch: .single, timing: .freeRun, perStreamTiming: false),
            RegimeDeclaration(
                batch: .upTo(speculativeRows), timing: .freeRun, perStreamTiming: false),
            RegimeDeclaration(batch: .single, timing: .teacherForced, perStreamTiming: false),
        ],
        multimodal: false,
        recurrentLayers: true,
        requiresKeepMask: false)

    public let servingModel: any LanguageModel
    public let tokenizer: any MLXLMCommon.Tokenizer
    public let eosTokenIDs: Set<Int>
    public let layerKinds: [CBv2LayerKind]
    public let loadedDecoders: [DecoderID]
    public let headProvenance: HeadProvenance?
    public let loadedModelType: String

    public let model: Inkling2Model
    private let drafter: (any CBv2MTPDrafter)?
    private let kvBytesCapacity: Int
    private let maxSequenceLength: Int

    private init(
        model: Inkling2Model,
        tokenizer: any MLXLMCommon.Tokenizer,
        eosTokenIDs: Set<Int>,
        loadedModelType: String,
        drafter: (any CBv2MTPDrafter)?,
        headProvenance: HeadProvenance?,
        kvBytesCapacity: Int,
        maxSequenceLength: Int
    ) {
        self.model = model
        self.servingModel = model
        self.tokenizer = tokenizer
        self.eosTokenIDs = eosTokenIDs
        self.loadedModelType = loadedModelType
        self.layerKinds = model.cbv2LayerKinds
        self.drafter = drafter
        self.headProvenance = headProvenance
        self.kvBytesCapacity = kvBytesCapacity
        self.maxSequenceLength = maxSequenceLength
        self.loadedDecoders = drafter == nil ? [.serial] : [.serial, .mtp]
    }

    // MARK: - Load & Adopt

    public static func load(
        _ directory: URL, options: RunnerLoadOptions
    ) async throws -> Inkling2Runner {
        let context = try await LLMModelFactory.shared.load(
            from: directory, using: Inkling2TokenizerLoader.shared)
        var adoptOptions = options
        adoptOptions.preloadedDrafter = try await loadDrafter(
            options: options, directory: directory, target: context.model)
        return try adopt(
            model: context.model,
            tokenizer: context.tokenizer,
            configuration: context.configuration,
            directory: directory,
            options: adoptOptions)
    }

    public static func adopt(
        model: any LanguageModel,
        tokenizer: any MLXLMCommon.Tokenizer,
        configuration: ModelConfiguration,
        directory: URL,
        options: RunnerLoadOptions
    ) throws -> Inkling2Runner {
        guard let inkling2 = model as? Inkling2Model else {
            throw RunnerError.unexpectedModel(
                "\(type(of: model)) — Inkling2Runner requires native Inkling2Model")
        }
        let modelType = try RunnerCheckpoint.modelType(at: directory)
        var eos = RunnerCheckpoint.eosTokenIDs(at: directory, tokenizer: tokenizer)
        eos.insert(200006)

        let drafter = options.preloadedDrafter
        var provenance: HeadProvenance?
        if drafter != nil {
            let drafterDir = options.drafterDirectory ?? directory
            provenance = try inlineMTPProvenance(at: drafterDir)
        }

        return Inkling2Runner(
            model: inkling2,
            tokenizer: tokenizer,
            eosTokenIDs: eos,
            loadedModelType: modelType,
            drafter: drafter,
            headProvenance: provenance,
            kvBytesCapacity: options.kvBytesCapacity,
            maxSequenceLength: options.maxSequenceLength)
    }

    public static func loadDrafter(
        options: RunnerLoadOptions,
        directory: URL,
        target: any LanguageModel
    ) async throws -> (any CBv2MTPDrafter)? {
        if let preloaded = options.preloadedDrafter {
            return preloaded
        }
        guard let inkling2 = target as? Inkling2Model else {
            throw RunnerError.unexpectedModel(
                "\(type(of: target)) — Inkling2DSparkDrafter requires native Inkling2Model")
        }
        let drafterDir = options.drafterDirectory ?? directory
        let mtpURL = drafterDir.appendingPathComponent("mtp.safetensors")
        guard FileManager.default.fileExists(atPath: mtpURL.path) else {
            if options.drafterDirectory != nil {
                throw RunnerError.drafterUnavailable(
                    "mtp.safetensors not found at \(drafterDir.path)")
            }
            return nil
        }
        do {
            return try Inkling2DSparkDrafter.load(directory: drafterDir, target: inkling2)
        } catch {
            throw RunnerError.drafterUnavailable("\(error)")
        }
    }

    /// SHA-256 + byte count over the inline `mtp.safetensors` file beside `config.json`.
    static func inlineMTPProvenance(at directory: URL) throws -> HeadProvenance {
        let mtpURL = directory.appendingPathComponent("mtp.safetensors")
        guard let handle = try? FileHandle(forReadingFrom: mtpURL) else {
            throw RunnerError.drafterUnavailable("cannot read \(mtpURL.path)")
        }
        defer { try? handle.close() }
        var hasher = SHA256()
        var bytes = 0
        while let chunk = try handle.read(upToCount: 8 * 1024 * 1024), !chunk.isEmpty {
            hasher.update(data: chunk)
            bytes += chunk.count
        }
        return HeadProvenance(
            sha256: hasher.finalize().map { String(format: "%02x", $0) }.joined(),
            bytes: bytes,
            fileCount: 1)
    }

    // MARK: - Serving

    private var activationDType: DType {
        model.cbv2RecurrentStateSpec.layers.first?.convDType ?? .bfloat16
    }

    public func loadSummary(
        weights: URL, options: RunnerLoadOptions
    ) -> RunnerLoadSummary {
        var summary = genericLoadSummary(weights: weights, options: options)
        summary.add("activation_dtype", "\(activationDType)")
        summary.add("loop_visits", model.configuration.text.visitCount)
        summary.add("dspark_visits", model.dsparkVisits.map(String.init).joined(separator: ","))
        if let drafter {
            summary.add(
                "draft_max_tokens",
                drafter.maximumDraftTokens.map(String.init) ?? "\(Self.maximumDrafterTokens)")
            summary.add(
                "draft_verification",
                drafter.requiredVerificationMode?.rawValue
                    ?? Inkling2DSparkDrafter.servingVerificationMode.rawValue)
        }
        return summary
    }

    private func layerDTypes() -> [DType] {
        Array(repeating: activationDType, count: layerKinds.count)
    }

    private func newCaches(
        _ make: (_ layerIndex: Int, _ kind: CBv2LayerKind) throws -> any CBv2AttendingLayerCache
    ) throws -> [any CBv2AttendingLayerCache] {
        try model.newCacheV2(makeLayerCache: make)
    }

    public func makeEngine(_ build: EngineBuild) throws -> any CBv2Engine {
        var alignedBuild = build
        if alignedBuild.schedulerConfig.prefillChunkSize < Self.defaultPrefillChunkAlignment {
            alignedBuild.schedulerConfig.prefillChunkSize = Self.defaultPrefillChunkAlignment
        }
        if alignedBuild.decoder == .mtp {
            alignedBuild.mtpConfig = alignedBuild.mtpConfig.requiring(
                Inkling2DSparkDrafter.servingVerificationMode)
        }
        return try RunnerEngineAssembly.makeEngine(
            manifest: Self.manifest,
            loadedDecoders: loadedDecoders,
            model: servingModel,
            tokenizer: tokenizer,
            layerKinds: layerKinds,
            newCaches: newCaches,
            nativePaged: NativePagedPlan(layerDTypes: layerDTypes()),
            steppable: nil,
            mtpDrafter: drafter,
            build: alignedBuild)
    }

    public func makeStepper() throws -> any TeacherForcedStepper {
        Inkling2PagedStepper(
            model: model,
            layerKinds: layerKinds,
            layerDTypes: layerDTypes(),
            kvBytesCapacity: max(kvBytesCapacity, 512 << 20),
            maxLength: maxSequenceLength)
    }
}

/// Single-row teacher-forced stepper driving native `Inkling2Model` over its
/// native segmented paged KV backend and recurrent convolution state.
final class Inkling2PagedStepper: TeacherForcedStepper {
    private let model: Inkling2Model
    private let adapter: CBv2SteppableLanguageModelAdapter
    private let layerKinds: [CBv2LayerKind]
    private let layerDTypes: [DType]
    private let kvBytesCapacity: Int
    private let maxLength: Int

    private var backend: PagedKVBackend?
    private var bank: CBv2LayerCacheBank?
    private var rowState: [CBv2SequenceKV?] = []
    private var recurrentState: CBv2RecurrentRequestState?
    public private(set) var forwards = 0

    init(
        model: Inkling2Model,
        layerKinds: [CBv2LayerKind],
        layerDTypes: [DType],
        kvBytesCapacity: Int,
        maxLength: Int
    ) {
        self.model = model
        self.adapter = CBv2SteppableLanguageModelAdapter(model)
        self.layerKinds = layerKinds
        self.layerDTypes = layerDTypes
        self.kvBytesCapacity = kvBytesCapacity
        self.maxLength = maxLength
    }

    deinit {
        try? releaseSession()
    }

    func begin() throws {
        try releaseSession()
        let maxBuffer = MLX.GPU.deviceInfo().maxBufferSize
        let paged = try PagedKVBackend.segmented(
            admittedGrantBytes: kvBytesCapacity,
            layerKinds: layerKinds,
            layerDTypes: layerDTypes,
            maxPrefillChunk: Inkling2Runner.defaultPrefillChunkAlignment,
            nominalMaxSequenceLength: maxLength,
            maxBufferLength: maxBuffer)
        let storage = paged.makeLayerCaches()
        let caches = model.newCacheV2 { index, _ in storage[index] }
        self.backend = paged
        self.bank = CBv2LayerCacheBank(caches: caches)
        self.rowState = try paged.makeSequenceState(
            layerKinds: layerKinds, promptLength: 0, maxLength: maxLength)
        self.recurrentState = try CBv2RecurrentRequestState(spec: model.cbv2RecurrentStateSpec)
        self.forwards = 0
    }

    func forward(_ tokens: [Int]) throws -> StepOutput {
        guard let bank, let recurrentState else { throw StepperError.notBegun }
        guard !tokens.isEmpty else { throw StepperError.emptyForward }
        let input = MLXArray(tokens.map { Int32($0) }).reshaped([1, tokens.count])
        let caches = bank.layerCaches(rowStates: [rowState])
        let evaluation = try recurrentState.bind()
        let full = adapter.forward(tokens: input, caches: caches, recurrentState: [evaluation])
        let roots = try evaluation.evaluate()
        let logits = full[0..., -1, 0...]
        let cacheState = caches.flatMap { ($0 as? KVCache)?.innerState() ?? [] }
        asyncEval([logits] + roots + cacheState)
        try evaluation.commit()
        forwards += 1
        return CBv2SingleRowStepper.stepOutput(lastPositionLogits: logits)
    }

    private func releaseSession() throws {
        if let recurrentState, !recurrentState.isReleased {
            do { try recurrentState.release() } catch {
                throw StepperError.recurrentLifecycle("\(error)")
            }
        }
        recurrentState = nil
        bank?.releaseBoundRows()
        if let backend, !rowState.isEmpty {
            backend.release(rowState)
        }
        rowState = []
        bank = nil
        backend = nil
    }
}
