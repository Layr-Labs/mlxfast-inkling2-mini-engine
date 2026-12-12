// One device descriptor is (live rows, fork code). Linear prefixes have
// code 0. Code 1 has parents [-1,0,0], code 2 has parents [-1,0,0,1].
// In a fork both rows >= 2 use the history ending at physical row t-2.
// Their logical depth is t-1. The fourth row extends only the primary.
import MLX

enum Inkling2TreeVerify {
    enum Fork: Int { case linear = 0, siblings, extended }

    // p1, p12 and p123 are cumulative. Only use probabilities from rows
    // actually selected by RowSkip. A dead Markov step can forward its
    // predecessor's probability and must never revive a linear proposal.
    private static let choose = MLXFast.metalKernel(
        name: "inkling2_tree4_select",
        inputNames: ["proposals", "topTwo", "p1", "p12", "p123", "limit", "params"],
        outputNames: ["ids", "count", "shape"],
        source: """
            const int n = clamp(limit[0], 1, 4);
            const int alt = topTwo[0];
            const float a = p1[0], b = as_type<float>(topTwo[1]);
            const float ab = p12[0], abc = p123[0];
            const bool low = params[12] > 0.0f && a < params[12];
            const float floorP = low ? 0.12f : params[10];
            const float upgrade = min(params[2], low ? 0.24f : params[11]);
            const bool fork = n >= 2 && alt >= 0 && alt != proposals[0]
                && isfinite(b) && b >= (n >= 3 ? floorP : max(floorP, upgrade));
            // Round costs for one through four active rows. Compare the
            // marginal reach to the cost relative to the best shorter tree.
            float best = 1.0f;
            int rows = 1, code = LINEAR;
            if (n >= 2 && 1.0f + a > 1.18f) {
                best = (1.0f + a) / 1.18f;
                rows = 2;
            }
            if (n >= 3 && 1.0f + a + ab > best * 1.36f) {
                best = (1.0f + a + ab) / 1.36f;
                rows = 3;
            }
            if (fork && 1.0f + a + b > best * 1.36f) {
                best = (1.0f + a + b) / 1.36f;
                rows = 3; code = SIBLINGS;
            }
            if (n == 4 && 1.0f + a + ab + abc > best * 1.54f) {
                best = (1.0f + a + ab + abc) / 1.54f;
                rows = 4; code = LINEAR;
            }
            if (fork && n >= 3 && 1.0f + a + b + ab > best * 1.54f) {
                rows = 4; code = EXTENDED;
            }
            ids[0] = proposals[0];
            ids[1] = code ? alt : proposals[1];
            ids[2] = code ? proposals[1] : proposals[2];
            count[0] = rows;
            shape[0] = code;
            """).prepare(
                template: [("LINEAR", Fork.linear.rawValue), ("SIBLINGS", Fork.siblings.rawValue),
                    ("EXTENDED", Fork.extended.rawValue)],
                grid: (1, 1, 1), threadGroup: (1, 1, 1),
                outputShapes: [[1, 3], [1], [1]], outputDTypes: [.int32, .int32, .int32])

    // The first two selections stay alive only until the final step. Their
    // original proposal order is also the input to the linear Markov chain.
    struct Builder {
        private var root: Inkling2DSparkRowSelection?
        private var prefix: MLXArray?

        mutating func select(
            _ step: Int, _ proposal: Inkling2DSparkRowSelection, parameters: MLXArray
        ) -> Inkling2DSparkRowSelection {
            if step == 0 { root = proposal }
            if step == 1 { prefix = proposal.probability }
            guard step == 2, let root, let topTwo = root.siblingState, let prefix,
                parameters.size >= 13, proposal.siblingState != nil, proposal.ids.shape == [1, 3],
                proposal.ids.dtype == .int32, topTwo.size == 2
            else { return proposal }
            let out = Inkling2TreeVerify.choose([
                proposal.ids, topTwo, root.probability, prefix, proposal.probability,
                proposal.rowCount, parameters,
            ])
            return .init(ids: out[0], probability: proposal.probability,
                rowCount: out[1], siblingState: out[2])
        }
    }
}
