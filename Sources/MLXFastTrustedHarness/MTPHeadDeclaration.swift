import CryptoKit
import Foundation
import MLXFastCore

// Head declaration & verification for the Inkling 2 Mini inline-MTP track
// (`inkling2-mini-mlx-v1`).
//
// THIS FILE IS TRUSTED CODE (outside `editablePaths`). It parses the
// participant's editable `mtp-head.manifest.json`, enforces pinned-only inline
// MTP head provenance (refusing `remote`, `in_branch`, and any external
// `source_url` / `r2:` / `path`), enforces the 2 GiB size cap, and verifies
// both the declared SHA-256 and the staged `mtp.safetensors` file on disk
// against the track contract (`fixtures/inkling2_mini_mlx_v1_track.json`).
//
// ONE DECODER (`inkling2-mini-mlx-v1`): `spec.decoder` names `mtp` (the inline
// 1-layer MTP / DSpark head `mtp.safetensors` inside
// `thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`).
// Any other decoder name (including `dflash` or `dspark`) is refused by name.

/// One parsed head declaration (`mtp-head.manifest.json`).
public struct MTPHeadDeclaration: Equatable, Sendable {
    public enum Source: String, Equatable, CaseIterable, Sendable {
        /// The head embedded in the organizer's pinned target checkpoint. The
        /// ONLY accepted source on `inkling2-mini-mlx-v1`.
        case pinned
        /// Retired: external fetch (`hf:` or `r2:`). Kept in the enum so
        /// submissions attempting it receive an explicit refusal naming the
        /// retired mode rather than an "unknown source" typo error.
        case remote
        /// Retired: in-branch weights directory. Kept for explicit refusal.
        case inBranch = "in_branch"
    }

    /// Which speculative decoder the declaration arms.
    public enum Decoder: String, Equatable, CaseIterable, Sendable {
        /// The inline MTP / DSpark drafter, this track's decoder and default.
        case mtp

        /// The track cap on what this decoder's declaration may bound (2 GiB).
        public var trackMaxBytes: Int {
            switch self {
            case .mtp: return 2_147_483_648
            }
        }

        /// How a refusal names this decoder's drafter.
        public var declarationNoun: String {
            switch self {
            case .mtp: return "MTP"
            }
        }
    }

    public let decoder: Decoder
    public let source: Source
    public let sourceURL: String?
    public let path: String?
    public let file: String?
    public let sha256: String?
    public let bytes: Int
    public let maxBytes: Int
    public let specEnabled: Bool
    public let numSpeculativeTokens: Int

    public init(
        source: Source,
        decoder: Decoder = .mtp,
        sourceURL: String? = nil,
        path: String? = nil,
        file: String? = nil,
        sha256: String? = nil,
        bytes: Int = 0,
        maxBytes: Int? = nil,
        specEnabled: Bool = false,
        numSpeculativeTokens: Int = 0
    ) {
        self.decoder = decoder
        self.source = source
        self.sourceURL = sourceURL
        self.path = path
        self.file = file
        self.sha256 = sha256
        self.bytes = bytes
        self.maxBytes = maxBytes ?? decoder.trackMaxBytes
        self.specEnabled = specEnabled
        self.numSpeculativeTokens = numSpeculativeTokens
    }

    /// 2 GiB, the head cap.
    public static let defaultMaxBytes = Decoder.mtp.trackMaxBytes

    /// The default when no manifest exists at all.
    public static let pinnedDefault = MTPHeadDeclaration(source: .pinned)

    public static let relativePath = "mtp-head.manifest.json"

    /// How a refusal names the head when no declaration has been parsed yet.
    public static let declarationNoun = Decoder.mtp.declarationNoun

    /// Parse a declaration, failing closed on anything malformed or non-pinned.
    public static func parse(
        contentsOf url: URL
    ) throws -> MTPHeadDeclaration {
        guard let data = FileManager.default.contents(atPath: url.path) else {
            throw MLXFastError.invalidInput(
                "the \(declarationNoun) head declaration at \(url.path) "
                    + "exists but could not be read; refusing to fall back to "
                    + "the pinned head")
        }
        return try parse(data: data, origin: url.path)
    }

    public static func parse(
        data: Data,
        origin: String
    ) throws -> MTPHeadDeclaration {
        guard let root = (try? JSONSerialization.jsonObject(with: data))
            as? [String: Any]
        else {
            throw MLXFastError.invalidInput(
                "the \(declarationNoun) head declaration at \(origin) is not a "
                    + "JSON object")
        }
        let spec = root["spec"] as? [String: Any]
        let rawDecoder = (spec?["decoder"] as? String) ?? Decoder.mtp.rawValue
        guard let decoder = Decoder(rawValue: rawDecoder) else {
            throw MLXFastError.invalidInput(
                "the head declaration at \(origin) names an unknown decoder "
                    + "'\(rawDecoder)'; this track declares "
                    + Decoder.allCases.map(\.rawValue).joined(separator: ", "))
        }
        let noun = decoder.declarationNoun

        let rawSource = (root["source"] as? String) ?? Source.pinned.rawValue
        guard let source = Source(rawValue: rawSource) else {
            throw MLXFastError.invalidInput(
                "the \(noun) head declaration at \(origin) names an unknown source "
                    + "'\(rawSource)'; expected one of "
                    + Source.allCases.map(\.rawValue).joined(separator: ", "))
        }
        let trackMaxBytes = decoder.trackMaxBytes
        let maxBytes = (root["max_bytes"] as? NSNumber)?.intValue
            ?? trackMaxBytes
        guard maxBytes > 0, maxBytes <= trackMaxBytes else {
            throw MLXFastError.invalidInput(
                "the \(noun) head declaration at \(origin) sets max_bytes "
                    + "\(maxBytes); it must be positive and may not exceed the "
                    + "\(decoder.rawValue) track cap \(trackMaxBytes)")
        }
        let sourceURL = root["source_url"] as? String
        let path = root["path"] as? String
        let file = root["file"] as? String
        let sha256 = (root["sha256"] as? String)?.lowercased()
        let bytes = (root["bytes"] as? NSNumber)?.intValue ?? 0
        let specEnabled = (spec?["enabled"] as? Bool) ?? false
        let numSpeculativeTokens = (spec?["num_speculative_tokens"] as? NSNumber)?.intValue ?? 0

        switch source {
        case .pinned:
            break
        case .remote:
            throw MLXFastError.invalidInput(
                "the \(noun) head declaration at \(origin) selects source "
                    + "'remote'; this track accepts source 'pinned' only. The "
                    + "\(noun) drafter is pinned inline in the target checkpoint "
                    + "(fixtures/inkling2_mini_mlx_v1_track.json), and custom "
                    + "drafter weights are not accepted. Declare a "
                    + "re-quantization of the pinned head instead")
        case .inBranch:
            throw MLXFastError.invalidInput(
                "the \(noun) head declaration at \(origin) selects source "
                    + "'in_branch'; this track accepts source 'pinned' only. A "
                    + "submission carries no drafter weights -- both the drafter and its source artifact "
                    + "are staged from their own pins -- so there is nothing an "
                    + "in-branch path could name. Declare a re-quantization of "
                    + "the pinned head instead")
        }

        if let sourceURL, !sourceURL.isEmpty {
            throw MLXFastError.invalidInput(
                "the \(noun) head declaration at \(origin) specifies source_url "
                    + "'\(sourceURL)'; external or r2: fetches are refused on "
                    + "this pinned-only track")
        }
        if let path, !path.isEmpty {
            throw MLXFastError.invalidInput(
                "the \(noun) head declaration at \(origin) specifies path "
                    + "'\(path)'; in-branch drafter paths are refused on this "
                    + "pinned-only track")
        }

        if let sha256, !sha256.isEmpty {
            let isValidHex = sha256.count == 64 && sha256.allSatisfy { $0.isHexDigit && !$0.isUppercase }
            guard isValidHex else {
                throw MLXFastError.invalidInput(
                    "the \(noun) head declaration at \(origin) has malformed sha256 "
                        + "'\(sha256)'; expected 64 lowercase hex characters")
            }
        }

        if bytes != 0 {
            guard bytes > 0 else {
                throw MLXFastError.invalidInput(
                    "the \(noun) head declaration at \(origin) states bytes "
                        + "\(bytes); a stated byte count must be positive")
            }
            guard bytes <= maxBytes else {
                throw MLXFastError.invalidInput(
                    "the declared \(noun) head is \(bytes) bytes, above the "
                        + "\(maxBytes)-byte cap in \(origin)")
            }
        }
        return MTPHeadDeclaration(
            source: source,
            decoder: decoder,
            sourceURL: sourceURL,
            path: path,
            file: file,
            sha256: sha256,
            bytes: bytes,
            maxBytes: maxBytes,
            specEnabled: specEnabled,
            numSpeculativeTokens: numSpeculativeTokens
        )
    }

    /// Result of verifying the declaration and staged inline MTP head against
    /// the track contract pin.
    public struct VerificationReport: Codable, Equatable, Sendable {
        public let source: String
        public let decoder: String
        public let specEnabled: Bool
        public let numSpeculativeTokens: Int
        public let expectedSHA256: String
        public let verifiedFilePath: String?
        public let verifiedBytes: Int64?
        public let verifiedSHA256: String?
    }

    /// Verify that this declaration matches the track contract's pinned inline
    /// MTP head SHA-256 and, when `weightsDirectory` is supplied (and either
    /// speculative decoding is enabled or `mtp.safetensors` is present or
    /// `requireWeightsFile` is true), verify the on-disk file's exact byte
    /// count and SHA-256 digest.
    public func verifyPinnedHead(
        contractSHA256: String,
        contractBytes: Int64? = nil,
        contractFile: String = "mtp.safetensors",
        weightsDirectory: URL? = nil,
        requireWeightsFile: Bool = false
    ) throws -> VerificationReport {
        guard source == .pinned else {
            throw MLXFastError.invalidInput(
                "pinned MTP head verification refused non-pinned source '\(source.rawValue)'")
        }
        let expectedHash = contractSHA256.lowercased()
        guard expectedHash.count == 64 && expectedHash.allSatisfy({ $0.isHexDigit }) else {
            throw MLXFastError.invalidInput(
                "contract mtp_head.sha256 '\(contractSHA256)' is not a 64-hex SHA-256 digest")
        }
        if let file, !file.isEmpty, file != contractFile {
            throw MLXFastError.invalidInput(
                "declared MTP head file '\(file)' does not match pinned contract file '\(contractFile)'")
        }
        if let declaredHash = sha256, !declaredHash.isEmpty, declaredHash != expectedHash {
            throw MLXFastError.invalidInput(
                "declared MTP head sha256 '\(declaredHash)' does not match pinned contract sha256 '\(expectedHash)'")
        }
        if let weightsDirectory {
            let headURL = weightsDirectory.appendingPathComponent(contractFile)
            let fileExists = FileManager.default.fileExists(atPath: headURL.path)
            let mustVerify = requireWeightsFile || (specEnabled && numSpeculativeTokens > 0) || fileExists
            if mustVerify {
                guard fileExists else {
                    throw MLXFastError.invalidInput(
                        "pinned inline MTP weights missing at \(headURL.path)")
                }
                let attrs = try FileManager.default.attributesOfItem(atPath: headURL.path)
                let actualBytes = (attrs[.size] as? NSNumber)?.int64Value ?? 0
                if let contractBytes, actualBytes != contractBytes {
                    throw MLXFastError.invalidInput(
                        "pinned MTP head at \(headURL.path) has \(actualBytes) bytes, expected \(contractBytes)")
                }
                if actualBytes > Int64(maxBytes) {
                    throw MLXFastError.invalidInput(
                        "pinned MTP head at \(headURL.path) is \(actualBytes) bytes, above max_bytes \(maxBytes)")
                }
                let actualHash = try Self.streamingSHA256(ofFileAt: headURL)
                guard actualHash == expectedHash else {
                    throw MLXFastError.invalidInput(
                        "pinned MTP head at \(headURL.path) SHA-256 '\(actualHash)' does not match contract pin '\(expectedHash)'")
                }
                return VerificationReport(
                    source: source.rawValue,
                    decoder: decoder.rawValue,
                    specEnabled: specEnabled,
                    numSpeculativeTokens: numSpeculativeTokens,
                    expectedSHA256: expectedHash,
                    verifiedFilePath: headURL.path,
                    verifiedBytes: actualBytes,
                    verifiedSHA256: actualHash
                )
            }
        }
        return VerificationReport(
            source: source.rawValue,
            decoder: decoder.rawValue,
            specEnabled: specEnabled,
            numSpeculativeTokens: numSpeculativeTokens,
            expectedSHA256: expectedHash,
            verifiedFilePath: nil,
            verifiedBytes: nil,
            verifiedSHA256: nil
        )
    }

    private static func streamingSHA256(ofFileAt url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256()
        while true {
            let chunk = try handle.read(upToCount: 4 * 1024 * 1024) ?? Data()
            if chunk.isEmpty { break }
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// Resolve a submission's declaration: absent file means `.pinnedDefault`;
    /// present file parses strictly and throws on anything malformed.
    public static func load(in workspaceRoot: URL) throws -> MTPHeadDeclaration {
        let url = workspaceRoot.appendingPathComponent(relativePath)
        guard FileManager.default.fileExists(atPath: url.path) else {
            return .pinnedDefault
        }
        return try parse(contentsOf: url)
    }
}
