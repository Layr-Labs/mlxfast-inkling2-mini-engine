import Foundation
import MLXFastCore

/// Tensor namespaces of the pinned Inkling 2 Mini checkpoint
/// (`model_type` "inkling2_loop", `thinkingmachines/Inkling-2-Mini`).
///
/// The text tower lives under `model.language_model.*` or `model.*` plus
/// `lm_head.*`. Any vision tensors carried beside the text tower in the
/// pinned shard (`model.vision_tower.*`, `model.vision_adapter.*`,
/// `model.vision_projection.*`, `vision_*`) are validated and passed through
/// byte-identical so the runtime loads the pinned shard unmodified (and skips
/// vision tensors at load).
enum Inkling2CheckpointLayout {
    static let modelTypes: Set<String> = ["inkling2_loop", "inkling2_loop_text"]

    static let textTowerPrefixes = ["model.language_model.", "model.", "lm_head."]
    static let visionPrefixes = [
        "model.vision_tower.", "model.vision_adapter.", "model.vision_projection.",
        "vision_tower.", "vision_adapter.", "vision_projection.",
    ]

    static func isTextTowerKey(_ key: String) -> Bool {
        textTowerPrefixes.contains { key.hasPrefix($0) } && !isVisionKey(key)
    }

    static func isVisionKey(_ key: String) -> Bool {
        visionPrefixes.contains { key.hasPrefix($0) }
    }

    static func isSelectedKey(_ key: String) -> Bool {
        isTextTowerKey(key) || isVisionKey(key)
    }

    static func validateIndexKeys<Keys: Sequence>(_ keys: Keys) throws
    where Keys.Element == String {
        var textTensorCount = 0
        for key in keys {
            if (key.hasPrefix("model.language_model.") || key.hasPrefix("model.")) && !isVisionKey(key) {
                textTensorCount += 1
            } else if !isTextTowerKey(key), !isVisionKey(key) {
                throw MLXFastError.invalidInput(
                    "inkling2_loop checkpoint tensor \(key) is outside the text tower and vision namespaces"
                )
            }
        }
        guard textTensorCount > 0 else {
            throw MLXFastError.invalidInput(
                "inkling2_loop checkpoint index contains no text tower tensors"
            )
        }
    }
}
