import Foundation
import MLX
import MLXLMCommon

/// A row limit affects expert work and acceptance, never target values in live rows.
enum Inkling2RowSkip {
    static let enabled = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ROW_SKIP"] != "0"
    static let threshold: Float = {
        let parsed = Float(ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ROW_SKIP_THRESHOLD"] ?? "")
        return parsed.flatMap { $0.isFinite ? $0 : nil } ?? 0.30
    }()
    private final class Constants: @unchecked Sendable {
        let one = MLXArray([Float(1)])
        let three = MLXArray([Int32(3)])
    }
    private static let constants = Constants()
    static var one: MLXArray { constants.one }
    static var three: MLXArray { constants.three }
    static var rows: MLXArray { CBv2MTPVerificationRowLimit.current?.array ?? three }

    /// The live-row count (int32 `[1]`) of a batch-1 verify graph of `rows >= 2` rows,
    /// bound only while the engine builds one. Kernels clamp it to `1 ... rows`; rows
    /// at or past it are dead: they skip their work and write zeros, never NaN.
    static func liveRows(batch: Int, rows: Int) -> MLXArray? {
        guard enabled, batch == 1, rows >= 2 else { return nil }
        return CBv2MTPVerificationRowLimit.current?.array
    }

    static func routingInputs(_ inputs: [MLXArray]) -> [MLXArray] {
        guard enabled else { return inputs }
        var result = inputs
        result.append(rows)
        return result
    }
}

struct Inkling2DSparkRowSelection {
    let ids: MLXArray
    let probability: MLXArray
    let rowCount: MLXArray
}
