import Foundation
import MLXFastCore
import Testing

@Test("the fixture names inkling2-mini-mlx-v1 and both serial and mtp modes")
func fixtureNamesTheTrack() throws {
    let object = try trackContractObject()
    #expect(object["schema_version"] as? Int == 1)
    #expect(object["track_id"] as? String == "inkling2-mini-mlx-v1")
    #expect(object["benchmark_name"] as? String == "mlxfast-inkling2-mini")
    #expect(object["runner_name"] as? String == "inkling2_loop")
    #expect(object["allowed_modes"] as? [String] == ["serial", "mtp"])
    #expect(object["kv_backend"] as? String == "paged")
    #expect(object["scored_batch_size"] as? Int == 1)
    #expect(object["decode_speedup_floor"] as? Double == 0.95)
    #expect(object["prefill_speedup_floor"] as? Double == 0.95)
    #expect(object["score_decode_weight"] as? Double == 0.75)
    #expect(object["score_prefill_weight"] as? Double == 0.25)
}

@Test("the target is pinned to thinkingmachines/Inkling-2-Mini")
func targetIsThePinnedCheckpoint() throws {
    let object = try trackContractObject()
    let target = try #require(object["target"] as? [String: Any])
    #expect(target["upstream_model_id"] as? String == "thinkingmachines/Inkling-2-Mini")
    #expect(target["upstream_revision"] as? String == "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9")
    #expect(target["architecture"] as? String == "Inkling2LoopForConditionalGeneration")
    #expect(target["model_type"] as? String == "inkling2_loop")
    #expect(target["text_model_type"] as? String == "inkling2_loop_text")
    #expect(isHex40(target["upstream_revision"]))
}

@Test("Dark Bloom vendored revisions are 40-hex SHAs matching d-inference")
func darkBloomRevisionsArePinned() throws {
    let object = try trackContractObject()
    #expect(object["d_inference_revision"] as? String == "2ac8691a3e37b02c78ab7c8ced1567f4a32df9fb")
    #expect(object["mlx_swift_revision"] as? String == "b1c94d29c5ddff16838fdc25b83fbe8fde48b3e8")
    #expect(object["mlx_swift_lm_revision"] as? String == "e684401f0222c20e579c65004b7e754212abebe3")
    #expect(isHex40(object["d_inference_revision"]))
    #expect(isHex40(object["mlx_swift_revision"]))
    #expect(isHex40(object["mlx_swift_lm_revision"]))
}

@Test("compiled golden pin matches the fixture target")
func compiledGoldenPinMatchesTarget() throws {
    let object = try trackContractObject()
    let target = try #require(object["target"] as? [String: Any])
    #expect(MLXFastConstants.referenceModelRepository == target["upstream_model_id"] as? String)
    #expect(MLXFastConstants.referenceModelRevision == target["upstream_revision"] as? String)
    #expect(MLXFastConstants.requiredGoldenModelType == "inkling2_loop")
    #expect(!ReferenceModelPin.pinned.isPending)
}

@Test("target geometry matches thinkingmachines/Inkling-2-Mini config.json")
func targetGeometryMatchesConfigFixture() throws {
    let configData = try Data(contentsOf: targetConfigFixtureURL)
    #expect(sha256Hex(configData) == targetConfigSHA256)

    let object = try trackContractObject()
    let target = try #require(object["target"] as? [String: Any])
    let text = try targetTextConfigObject()

    for key in [
        "num_hidden_layers", "hidden_size", "vocab_size",
        "num_attention_heads", "num_key_value_heads", "head_dim",
        "n_routed_experts", "num_experts_per_tok",
    ] {
        #expect(target[key] as? Int == text[key] as? Int, "target.\(key) mismatch")
    }

    #expect(text["num_hidden_layers"] as? Int == 24)
    #expect(text["hidden_size"] as? Int == 2_304)
    #expect(text["vocab_size"] as? Int == 201_024)
    #expect(text["sliding_window_size"] as? Int == 1_024)

    let localIds = try #require(text["local_layer_ids"] as? [Int])
    #expect(localIds.count == 20)
    let loop = try #require(text["loop_config"] as? [String: Any])
    #expect(loop["core_start"] as? Int == 6)
    #expect(loop["core_end"] as? Int == 18)
    #expect(loop["num_passes"] as? Int == 3)
}

@Test("MTP DSpark drafter contract matches config.json and weights manifest")
func mtpDrafterContractMatchesConfigAndManifest() throws {
    let config = try targetConfigObject()
    let mtp = try #require(config["mtp_config"] as? [String: Any])
    #expect(mtp["num_hidden_layers"] as? Int == 3)
    #expect(mtp["markov_head_type"] as? String == "rnn_hidden")
    #expect(mtp["block_size"] as? Int == 8)
    #expect(mtp["target_layer_ids"] as? [Int] == [5, 23, 41, 48])

    let records = try targetManifestRecords()
    #expect(records.count == 12)
    let byPath = Dictionary(uniqueKeysWithValues: records.map { ($0.path, $0.sha256) })
    #expect(byPath["config.json"] == targetConfigSHA256)
    #expect(isHex64(byPath["model-00001-of-00001.safetensors"]))
    #expect(isHex64(byPath["mtp.safetensors"]))
}
