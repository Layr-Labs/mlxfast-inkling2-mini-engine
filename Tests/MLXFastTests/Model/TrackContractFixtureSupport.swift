import CryptoKit
import Foundation
import MLXFastCore
import Testing

/// Fixture locations and pins for `inkling2-mini-mlx-v1`.
let trackGoldenSentinel = "INKLING2-MINI-MLX-V1-PENDING-ORGANIZER"

/// SHA-256 of `thinkingmachines/Inkling-2-Mini` @ `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`'s `config.json`.
let targetConfigSHA256 =
    "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2"

private let repositoryRoot = URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent()
    .deletingLastPathComponent()
    .deletingLastPathComponent()
    .deletingLastPathComponent()

let trackContractURL = repositoryRoot
    .appendingPathComponent("fixtures/inkling2_mini_mlx_v1_track.json")

let targetConfigFixtureURL = repositoryRoot
    .appendingPathComponent("fixtures/inkling2_mini_config.json")

let targetManifestURL = repositoryRoot
    .appendingPathComponent("fixtures/inkling2-weights.sha256")

let headDeclarationURL = repositoryRoot
    .appendingPathComponent("mtp-head.manifest.json")

func jsonObject(at url: URL, describedAs description: String) throws -> [String: Any] {
    guard let object = try JSONSerialization.jsonObject(
        with: try Data(contentsOf: url)
    ) as? [String: Any] else {
        throw MLXFastError.invalidInput("\(description) must be a JSON object")
    }
    return object
}

func trackContractObject() throws -> [String: Any] {
    try jsonObject(at: trackContractURL, describedAs: "the track contract fixture")
}

func targetConfigObject() throws -> [String: Any] {
    try jsonObject(at: targetConfigFixtureURL, describedAs: "the target config fixture")
}

func targetTextConfigObject() throws -> [String: Any] {
    let config = try targetConfigObject()
    return try #require(
        config["text_config"] as? [String: Any],
        "the target config fixture carries no text_config")
}

struct WeightManifestRecord: Equatable {
    let sha256: String
    let bytes: Int64
    let path: String
}

func targetManifestRecords() throws -> [WeightManifestRecord] {
    let text = try String(contentsOf: targetManifestURL, encoding: .utf8)
    return try text.split(separator: "\n").compactMap { rawLine -> WeightManifestRecord? in
        let line = rawLine.trimmingCharacters(in: .whitespaces)
        guard !line.isEmpty, !line.hasPrefix("#") else { return nil }
        let fields = line.split(separator: " ", maxSplits: 2, omittingEmptySubsequences: true)
        guard fields.count == 3, let byteCount = Int64(fields[1]), byteCount > 0 else {
            throw MLXFastError.invalidInput(
                "manifest record is not <sha256> <bytes> <path>: \(line)")
        }
        return WeightManifestRecord(
            sha256: String(fields[0]),
            bytes: byteCount,
            path: String(fields[2]).trimmingCharacters(in: .whitespaces)
        )
    }
}

func sha256Hex(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

func isHex64(_ value: Any?) -> Bool {
    guard let text = value as? String, text.count == 64 else { return false }
    return text.allSatisfy { $0.isHexDigit && !$0.isUppercase }
}

func isHex40(_ value: Any?) -> Bool {
    guard let text = value as? String, text.count == 40 else { return false }
    return text.allSatisfy { $0.isHexDigit && !$0.isUppercase }
}
