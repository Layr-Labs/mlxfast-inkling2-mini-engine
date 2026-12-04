import Foundation
import MLXLLM
import MLXLMCommon
import MLXRunners
import Testing

@Suite("Inkling2Runner contract")
struct Inkling2RunnerContractTests {

    @Test("Manifest declares paged KV and both serial and MTP decoders")
    func manifestContract() {
        let m = Inkling2Runner.manifest
        #expect(m.runnerID == "layr/inkling2-mini")
        #expect(m.modelTypes == ["inkling2_loop", "inkling2_loop_text"])
        #expect(m.kvBackends == [.paged])
        #expect(m.engine.supportsPagedKV)
        #expect(m.engine.requiresNativePagedKV)
        #expect(m.engine.supportsMTP)
        #expect(m.recurrentLayers)

        let modes = m.decoders.map(\.mode)
        #expect(modes == ["serial", "mtp"])
        let mtp = m.decoders.first { $0.mode == "mtp" }
        #expect(mtp?.drafter == .embeddedHead)
        #expect(mtp?.state == .requestStateful)
        #expect(mtp?.depth == 1 ... 7)
    }

    @Test("RunnerRegistry resolves inkling2_loop and inkling2_loop_text to Inkling2Runner")
    func registryResolution() throws {
        let loop = try RunnerRegistry.shared.resolve(modelType: "inkling2_loop")
        let text = try RunnerRegistry.shared.resolve(modelType: "inkling2_loop_text")
        #expect(loop.manifest.runnerID == "layr/inkling2-mini")
        #expect(text.manifest.runnerID == "layr/inkling2-mini")
    }

    @Test("Contiguous KV backend is refused by manifest check")
    func refusesContiguousKV() {
        let build = EngineBuild(kvBackend: .contiguous, kvBytesCapacity: 1 << 30)
        let refusal = RunnerEngineAssembly.backendRefusal(
            manifest: Inkling2Runner.manifest, build: build)
        #expect(refusal == .kvBackendRefused(requested: "contiguous", declared: ["paged"]))
    }
}
