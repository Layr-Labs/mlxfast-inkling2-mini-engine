import Foundation
import MLX
import MLXLMCommon

/// Cost-aware mid-verify row pruning.
///
/// In a verify graph the routed experts of all live rows are read once per
/// layer (their union). The last live row's *marginal* experts (routed by it
/// but by no earlier live row) are bytes paid only for that row's acceptance.
/// After the first `layers` MoE visits of a verify graph, a one-thread kernel
/// sums the last live row's marginal expert count; if it exceeds `budget`, the
/// graph's device row limit is narrowed by one row. Every kernel bound later
/// (routers and their expert plans, experts, attention, certified head,
/// acceptance packet) reads the narrowed scalar, so the pruned row's marginal
/// experts are no longer read and its draft can never be accepted (the packet
/// turns it into `-2`). Each kernel sees one limit for its whole launch, every
/// (rows, limit) pair it can see already occurs with a draft-time limit, and
/// target values of live rows never depend on the limit value: the emitted
/// tokens are unchanged (lossless); only the acceptance length can be.
enum Inkling2RowPrune {
    private static func env(_ name: String) -> String? {
        ProcessInfo.processInfo.environment[name]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
    }
    private static func intEnv(_ name: String, _ fallback: Int) -> Int {
        env(name).flatMap { Int($0) } ?? fallback
    }

    /// `DARKBLOOM_INKLING2_ROW_PRUNE` (default on; `0` restores the draft-time limit only).
    static let enabled: Bool = env("DARKBLOOM_INKLING2_ROW_PRUNE").map { !["0", "false", "off", "no"].contains($0) } ?? true
    /// MoE visits accumulated before the single decision (default 2: the first two layers).
    static let layers: Int = max(1, intEnv("DARKBLOOM_INKLING2_ROW_PRUNE_LAYERS", 2))
    /// Accumulated marginal experts above which the last live row is pruned. Default 12 of
    /// 16 possible over two visits of top-8 routing: the row must bring at least 13 experts
    /// no earlier live row reads, i.e. its routing is >= ~80% disjoint from the rest.
    static let budget: Int = intEnv("DARKBLOOM_INKLING2_ROW_PRUNE_BUDGET", 12)
    /// Lowest prunable row index (default 2: the carry row and the first draft row are never pruned).
    static let minRow: Int = max(1, intEnv("DARKBLOOM_INKLING2_ROW_PRUNE_MIN_ROW", 2))

    static var active: Bool { enabled && Inkling2RowSkip.enabled && Inkling2Diagnostics.section == nil }

    private final class Constants: @unchecked Sendable {
        let zero = MLXArray([Int32(0)])
        let accumulate = MLXArray([Int32(Inkling2RowPrune.budget), Int32(Inkling2RowPrune.minRow), Int32(0), Int32(0)])
        let decide = MLXArray([Int32(Inkling2RowPrune.budget), Int32(Inkling2RowPrune.minRow), Int32(1), Int32(0)])
        init() { eval(zero, accumulate, decide) }
    }
    private static let constants = Constants()

    /// One thread: union bitmask of rows `0 ..< last`, popcount of `last`'s
    /// experts outside it, accumulate, decide on the final visit.
    static let kernel = MLXFast.metalKernel(
        name: "inkling2_row_prune",
        inputNames: ["indices", "live", "acc", "params"],
        outputNames: ["liveOut", "accOut"],
        source: """
            if (thread_position_in_grid.x != 0) return;
            const int rows = int(indices_shape[0]);
            const int topk = int(indices_shape[1]);
            const int budget = params[0], minRow = params[1], decide = params[2];
            const int lr = min(rows, max(1, live[0]));
            const int last = lr - 1;
            if (last < minRow) {
                liveOut[0] = live[0];
                accOut[0] = acc[0];
                return;
            }
            uint u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
            int m = 0;
            for (int r = 0; r <= last; ++r) {
                uint c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
                for (int j = 0; j < topk; ++j) {
                    const uint e = uint(indices[r * topk + j]) & 127u;
                    const uint bit = 1u << (e & 31u);
                    const uint w = e >> 5u;
                    if (w == 0u) c0 |= bit; else if (w == 1u) c1 |= bit;
                    else if (w == 2u) c2 |= bit; else c3 |= bit;
                }
                if (r == last) {
                    m = int(popcount(c0 & ~u0) + popcount(c1 & ~u1) + popcount(c2 & ~u2) + popcount(c3 & ~u3));
                }
                u0 |= c0; u1 |= c1; u2 |= c2; u3 |= c3;
            }
            const int total = acc[0] + m;
            accOut[0] = total;
            liveOut[0] = (decide != 0 && total > budget) ? last : live[0];
            """)

    /// Called once per MoE visit of a single-batch verify graph with at least three rows,
    /// after the visit's experts and post-MLP kernels are bound. Earlier visits only
    /// accumulate; the decision visit narrows the graph limit for every later kernel.
    static func visit(indices: MLXArray, rows: Int) {
        guard active, rows >= 3, rows <= 8, indices.ndim == 2, indices.dim(0) == rows,
            indices.dim(1) <= 32, let value = CBv2MTPVerificationRowLimit.current
        else { return }
        let box = value.box
        box.visits += 1
        guard box.visits <= layers else { return }
        let decide = box.visits == layers
        let out = kernel(
            [indices, box.array, box.scratch ?? constants.zero, decide ? constants.decide : constants.accumulate],
            grid: (32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[1], [1]], outputDTypes: [.int32, .int32])
        box.scratch = out[1]
        if decide { box.narrow(to: out[0]) }
    }
}
