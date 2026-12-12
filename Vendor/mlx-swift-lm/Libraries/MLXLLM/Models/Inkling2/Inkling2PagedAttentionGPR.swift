// Copyright © 2026 Eigen Labs.
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// Register-pressure rewrite of the decode `fusedPrep` attention kernel (0-ULP).
/// Values the epilogue needs are re-read from threadgroup memory instead of staying live
/// across the P*V phase, and the sibling-mask branches fold into one equivalent form.
/// `DARKBLOOM_AG_ENABLE=0` restores the record source. A missing anchor keeps the record source.
enum Inkling2AttnGPR {
    static let enabled = ProcessInfo.processInfo.environment["DARKBLOOM_AG_ENABLE"] != "0"

    /// Sliding-window variant also folds the sibling masks; both stash the epilogue scalars.
    private static func stashNames(full: Bool) -> [String] {
        full
            ? ["b", "z", "L", "maxparts", "nrows", "qstart", "base", "i0", "live_cap", "pfirst", "sib", "kvh"]
            : ["window", "i0", "pairs", "live_cap", "pfirst", "sib", "p", "part_active"]
    }

    private static func swap(_ s: String, _ old: String, _ new: String) -> String? {
        guard s.components(separatedBy: old).count == 2 else { return nil }
        return s.replacingOccurrences(of: old, with: new)
    }

    private static func between(_ s: String, from: String, to: String, with new: String) -> String? {
        guard let a = s.range(of: from), let b = s.range(of: to, range: a.upperBound..<s.endIndex)
        else { return nil }
        return String(s[s.startIndex..<a.lowerBound]) + new + String(s[b.lowerBound...])
    }

    static func header(_ h: String, full: Bool) -> String {
        guard enabled, !full else { return h }
        let tag = "inline float page_qk_bias_tmax_tg("
        guard let k = h.range(of: tag) else { return h }
        let head = String(h[h.startIndex..<k.lowerBound])
        var t = String(h[k.lowerBound...])
        let maskFrom = "    if (__builtin_expect(sib_skip_k < 0 || kp0 + 16 <= sib_skip_k, 1)) {"
        let mask = """
                {
                    const int k00m = kp0 + fc.x;
                    s0.thread_elements()[0] = (qpos >= 0 && k00m >= lo && ((k00m <= qpos && k00m != sib_skip_k) || k00m == sib_self_k)) ? s0.thread_elements()[0] : -INFINITY;
                    s0.thread_elements()[1] = (qpos >= 0 && k00m + 1 >= lo && ((k00m + 1 <= qpos && k00m + 1 != sib_skip_k) || k00m + 1 == sib_self_k)) ? s0.thread_elements()[1] : -INFINITY;
                    s1.thread_elements()[0] = (qpos >= 0 && k00m + 8 >= lo && ((k00m + 8 <= qpos && k00m + 8 != sib_skip_k) || k00m + 8 == sib_self_k)) ? s1.thread_elements()[0] : -INFINITY;
                    s1.thread_elements()[1] = (qpos >= 0 && k00m + 9 >= lo && ((k00m + 9 <= qpos && k00m + 9 != sib_skip_k) || k00m + 9 == sib_self_k)) ? s1.thread_elements()[1] : -INFINITY;
                }

            """
        guard let m = between(t, from: maskFrom, to: "    float tmax = max(", with: mask),
            let u = swap(
                m, "                if (has_self) {\n                    const int kx",
                "                {\n                    const int kx")
        else { return h }
        t = u
        return head + t
    }

    static func body(_ b: String, full: Bool) -> String {
        guard enabled else { return b }
        let names = stashNames(full: full)
        let order = [
            "b", "z", "L", "maxparts", "nrows", "qstart", "base", "window", "i0", "pairs",
            "live_cap", "pfirst", "sib", "p", "part_active", "kvh",
        ]
        let used = order.filter { names.contains($0) }
        let boolNames: Set<String> = ["sib", "part_active"]
        var writes = ""
        var reads = ""
        for (i, n) in used.enumerated() {
            writes += "tg_meta[\(i)]=\(boolNames.contains(n) ? "int(\(n))" : n); "
            reads +=
                boolNames.contains(n)
                ? "    const bool \(n) = tg_meta[\(i)] != 0;\n"
                : "    const int \(n) = tg_meta[\(i)];\n"
        }
        let stashAnchor = "    const int d_blk = pk, c_base = d_blk * C_PER_SG;\n"
        let stash =
            "    threadgroup int tg_meta[16];\n    if (tid == 0) { \(writes)}\n"
            + "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        guard let s1 = swap(b, stashAnchor, stash + stashAnchor),
            let s2 = swap(
                s1, "    using VecF = vec<float, E>;", "    {\n" + reads + "    using VecF = vec<float, E>;")
        else { return b }
        return s2 + "\n}\n"
    }
}
