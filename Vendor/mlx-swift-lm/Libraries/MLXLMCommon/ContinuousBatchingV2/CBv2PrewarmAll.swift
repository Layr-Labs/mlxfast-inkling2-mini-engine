import Foundation

/// `DARKBLOOM_PREWARM_ALL` (default ON): build at load/warm time every Metal pipeline a timed
/// decode would otherwise compile lazily on first use. Compile-only; no math or state change.
public enum CBv2PrewarmAll {
    public static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_PREWARM_ALL"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    public static let inkling2ExtraEnabled = enabled
        && ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_WARM_EXTRA"] != "0"

    /// Prompt lengths whose row-templated first-round kernels are pre-built.
    public static let promptRows: [Int] = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_PREWARM_PROMPT_ROWS"] ?? "512"
        return raw.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
    }()
}
