import Foundation
import MLX

/// Confidence-gated per-round draft depth.
///
/// The manifest declares the largest verify window the engine may build
/// (`spec.num_speculative_tokens`); the drafter narrows it to `kmax` through
/// its own `maximumDraftTokens` (the round driver takes the minimum), so the
/// default `kmax = 4` drafts up to four positions per round (`kmax = 2` is the
/// record depth-2 round, sibling root-fork included).
///
/// With `kmax` in 3...4 every round drafts up to `kmax` positions, and the
/// row-skip gate keeps verify row `j + 1` only while the drafter's cumulative
/// top-1 probability through position `j` is at least `tau[j]`
/// (`rowCount = 1 + #leading positions that pass`). The row limit is a
/// device scalar: dead Markov steps are gated on the GPU and rows past the
/// limit skip routed-expert work and cannot be accepted, so the gate costs no
/// host sync and never changes a committed token (the target's greedy token
/// decides acceptance of every live row). The sibling root-fork is a W=3
/// carrier of the depth-2 kernels, so it is active only on depth-2 rounds.
///
/// Knobs: `INKLING2_ADAPT_KMAX` (default 4, clamped to 1...7; the row-skip
/// gate covers depths 2...4, deeper rounds verify every drafted row),
/// `INKLING2_ADAPT_TAU` (comma list `tau1,tau2,tau3,tau4`; an empty entry keeps
/// that position's `DARKBLOOM_INKLING2_ROW_SKIP_Tj` / default threshold),
/// `INKLING2_ADAPT_STATS=1` (stderr summary at exit: verify-row histogram,
/// extension fire rate, accepted-length histogram; reads the already computed
/// row limit back to the host, so diagnostics only).
public enum Inkling2AdaptiveDepth {
    /// Depth cap of the serving drafter (`Inkling2DSparkDrafter.load`).
    public static var kmax: Int { explicitKmax ?? 4 }

    /// `INKLING2_ADAPT_KMAX` when set; a drafter built without a depth cap uses it.
    public static let explicitKmax: Int? = {
        guard let raw = ProcessInfo.processInfo.environment["INKLING2_ADAPT_KMAX"],
            let value = Int(raw.trimmingCharacters(in: .whitespaces))
        else { return nil }
        return min(max(value, 1), 7)
    }()

    /// `tau[j]` for position `j + 1`, or nil to keep the row-skip default.
    static let tau: [Float?] = {
        guard let raw = ProcessInfo.processInfo.environment["INKLING2_ADAPT_TAU"] else { return [] }
        return raw.split(separator: ",", omittingEmptySubsequences: false).map {
            Float($0.trimmingCharacters(in: .whitespaces)).flatMap { $0.isFinite ? $0 : nil }
        }
    }()

    static func threshold(position: Int) -> Float? {
        position >= 1 && position <= tau.count ? tau[position - 1] : nil
    }

    public static let statsEnabled: Bool =
        ProcessInfo.processInfo.environment["INKLING2_ADAPT_STATS"] == "1"

    private final class Stats: @unchecked Sendable {
        let lock = NSLock()
        var rounds = 0
        var rows = [Int](repeating: 0, count: 9)
        var accepted = [Int](repeating: 0, count: 9)
        var extended = 0
        var extendedAccepted = 0
        var registered = false
    }
    private static let stats = Stats()

    /// One finalized round: `rowLimit` is the verify row limit the round ran
    /// with (nil: no limit, every drafted row live), `depth` the drafted
    /// positions, `acceptedDrafts` the drafts the target accepted.
    static func record(rowLimit: MLXArray?, depth: Int, acceptedDrafts: Int) {
        guard statsEnabled else { return }
        let live = rowLimit.map { min(Int($0[0].item(Int32.self)), depth + 1) } ?? (depth + 1)
        stats.lock.lock()
        defer { stats.lock.unlock() }
        if !stats.registered {
            stats.registered = true
            atexit { Inkling2AdaptiveDepth.report() }
        }
        stats.rounds += 1
        stats.rows[min(max(live, 0), 8)] += 1
        stats.accepted[min(max(acceptedDrafts, 0), 8)] += 1
        if live > 3 {
            stats.extended += 1
            if acceptedDrafts > 2 { stats.extendedAccepted += 1 }
        }
    }

    public static func report() {
        guard statsEnabled else { return }
        stats.lock.lock()
        defer { stats.lock.unlock() }
        let n = max(stats.rounds, 1)
        let committed = stats.accepted.enumerated().reduce(0) { $0 + ($1.offset + 1) * $1.element }
        let line =
            "[inkling2-adapt] kmax=\(explicitKmax.map(String.init) ?? "unset") tau=\(tau.map { $0.map { "\($0)" } ?? "-" }) "
            + "rounds=\(stats.rounds) verifyRows=\(stats.rows) "
            + "extended=\(stats.extended) (\(String(format: "%.1f", 100 * Double(stats.extended) / Double(n)))%) "
            + "extendedAcceptedPast2=\(stats.extendedAccepted) acceptedDrafts=\(stats.accepted) "
            + "tokensPerRound=\(String(format: "%.3f", Double(committed) / Double(n)))\n"
        FileHandle.standardError.write(line.data(using: .utf8)!)
    }
}
