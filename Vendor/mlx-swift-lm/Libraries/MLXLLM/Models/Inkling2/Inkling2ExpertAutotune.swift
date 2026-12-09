// Load-time, bit-checked autotuner of the decode expert GEMV geometry.
//
// Only knobs that leave every output's arithmetic order untouched are eligible (rows per
// lane, split of the gate/up and down GEMV between lanes, shift-register prefetch depth,
// the multi-pair load/decode scheduling and the threadgroup size of the planned grouped
// GEMVs): they change which lane loads what and when, never which products are added in
// which order. Each candidate is nevertheless compared bitwise (memcmp of the output
// bytes) against the incumbent on the model's real expert weights; any difference drops
// it. Survivors are timed against the current best round-robin (alternating order) and
// adopted only when faster by at least `margin` with consistent per-round wins. Every
// failure path, an exhausted time budget and `DARKBLOOM_INKLING2_AUTOTUNE=0` leave the
// incumbent (the env-knob defaults) in place.
import Foundation
import MLX
import MLXLMCommon

/// One resolved geometry of the expert GEMVs of a step (all fields exact-order knobs).
struct Inkling2ExpertTune: Equatable {
    /// 2: version-2 one-row GEMVs (default); 1: one thread per output.
    var version: Int
    /// Gate/up rows per lane of the one-row GEMV (1 or 2).
    var ru: Int
    /// Down rows per lane of the one-row GEMV (1 or 2).
    var rd: Int
    /// Gate/up rows per lane of the grouped GEMVs (1 or 2).
    var gru: Int
    /// NVFP4 Sc5 prefetch depth (up, down) and multi-pair option.
    var sc5UpPF: Int
    var sc5DownPF: Int
    var sc5Opt: Int
    /// MXFP8 Sc3 prefetch depth (up, down) and multi-pair option.
    var mxUpPF: Int
    var mxDownPF: Int
    var mxOpt: Int
    /// Threadgroup sizes of the planned grouped GEMVs.
    var upThreads: Int
    var downThreads: Int

    /// The env-knob configuration the kernels ran before the autotuner existed.
    static var incumbent: Inkling2ExpertTune {
        typealias K = Inkling2Kernels
        return Inkling2ExpertTune(
            version: K.expertGemvVersion, ru: K.expertUpRowsPerLane, rd: K.expertDownRowsPerLane,
            gru: K.expertGroupUpRowsPerLane, sc5UpPF: K.expertSc5UpPrefetch,
            sc5DownPF: K.expertSc5DownPrefetch, sc5Opt: K.expertSc5MultiPairOpt,
            mxUpPF: K.expertMxSc3UpPrefetch, mxDownPF: K.expertMxSc3DownPrefetch,
            mxOpt: K.expertMxfp8MultiPairOpt, upThreads: K.expertGroupUpThreads,
            downThreads: K.expertGroupDownThreads)
    }

    var description: String {
        "v\(version) ru=\(ru) rd=\(rd) gru=\(gru) sc5[pf=\(sc5UpPF)/\(sc5DownPF) opt=\(sc5Opt)] "
            + "mx[pf=\(mxUpPF)/\(mxDownPF) opt=\(mxOpt)] tg=\(upThreads)/\(downThreads)"
    }
}

enum Inkling2ExpertAutotune {
    /// `DARKBLOOM_INKLING2_AUTOTUNE=0` keeps exactly the incumbent (default on).
    static let enabled = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_AUTOTUNE"] != "0"

    /// Chosen geometry per row count (1, 2, 3), written once at load; absent: incumbent.
    nonisolated(unsafe) static var table: [Int: Inkling2ExpertTune] = [:]
    /// Candidate under test (set only around graph construction while tuning).
    nonisolated(unsafe) static var override: Inkling2ExpertTune?

    /// The geometry `expertsUpDown` builds a step of `rows` rows with.
    static func tune(rows: Int) -> Inkling2ExpertTune {
        if let o = override { return o }
        if enabled, let t = table[rows] { return t }
        return .incumbent
    }

    // MARK: Budget and adoption rule

    /// Exploration stops here (seconds after the start); confirmations may run to `hardBudget`.
    static let exploreBudget = 1.15
    static let hardBudget = 1.45
    /// A candidate is adopted only when its median paired time ratio is at most this ...
    static let maxRatio = 0.98
    /// ... and it wins at least this many of `rounds` paired rounds.
    static let rounds = 7
    static let minWins = 6
    static let confirmRounds = 9
    static let confirmWins = 8
    static let maxLayers = 6
    static let timedLayers = 4

    private struct Case {
        let layer: Int
        let gateUp, down: Inkling2ExpertWeights
        let gateCap, upCap: Float
        let topK: Int
    }

    private struct Inputs {
        let c: Case
        let x: MLXArray
        let idx: MLXArray
    }

    private static func now() -> Double {
        Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) * 1e-9
    }

    private static func log(_ s: String) {
        FileHandle.standardError.write(Data(("[Inkling2Autotune] " + s + "\n").utf8))
    }

    private struct Rng {
        var s: UInt64
        mutating func next() -> UInt64 {
            s &+= 0x9E37_79B9_7F4A_7C15
            var z = s
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
        mutating func unit() -> Float { Float(next() >> 40) / Float(1 << 24) * 2 - 1 }
    }

    /// `k` distinct experts of `experts`, deterministic in `rng`.
    private static func pick(_ k: Int, of experts: Int, _ rng: inout Rng) -> [UInt32] {
        var pool = Array(0 ..< UInt32(experts))
        for i in 0 ..< k {
            let j = i + Int(rng.next() % UInt64(experts - i))
            pool.swapAt(i, j)
        }
        return Array(pool[0 ..< k])
    }

    /// Inputs of `rows` rows. Scenario 0: distinct experts per row; 1: every row routed to
    /// the same experts (every expert has `rows` pairs); 2: half the experts shared.
    private static func inputs(
        _ c: Case, rows: Int, scenario: Int, hidden: Int, dtype: DType
    ) -> Inputs {
        var rng = Rng(s: UInt64(c.layer + 1) &* 0x1234_5678_9ABC &+ UInt64(scenario * 7919 + rows))
        let experts = c.gateUp.experts
        var xs = [Float](repeating: 0, count: rows * hidden)
        for i in 0 ..< xs.count { xs[i] = rng.unit() * 1.7 }
        var ids: [UInt32] = []
        let shared = pick(c.topK, of: experts, &rng)
        for r in 0 ..< rows {
            switch scenario {
            case 1: ids += shared
            case 2:
                let own = pick(c.topK, of: experts, &rng)
                var row = Array(shared[0 ..< c.topK / 2])
                for e in own where row.count < c.topK && !row.contains(e) { row.append(e) }
                ids += row
            default: _ = r; ids += pick(c.topK, of: experts, &rng)
            }
        }
        return Inputs(
            c: c, x: MLXArray(xs, [rows, hidden]).asType(dtype),
            idx: MLXArray(ids, [rows, c.topK]))
    }

    private static func call(_ t: Inkling2ExpertTune, _ i: Inputs) -> MLXArray? {
        override = t
        defer { override = nil }
        return Inkling2Kernels.expertsUpDown(
            i.x, indices: i.idx, gateUp: i.c.gateUp, down: i.c.down, gateCap: i.c.gateCap,
            upCap: i.c.upCap)
    }

    /// Set when an MLX error (for example a Metal compile failure) was caught: tuning stops
    /// and the incumbent stays.
    nonisolated(unsafe) private static var errored = false

    /// Output bytes of `t` on every input, or nil if a launch is not covered or MLX raised
    /// an error (caught, never fatal). The first run of a candidate is where it compiles.
    private static func outputs(_ t: Inkling2ExpertTune, _ ins: [Inputs]) -> [Data]? {
        if errored { return nil }
        do {
            return try MLX.withError { _ -> [Data]? in
                var outs: [MLXArray] = []
                for i in ins {
                    guard let o = call(t, i) else { return nil }
                    outs.append(o)
                }
                eval(outs)
                return outs.map { $0.asData(noCopy: false) }
            }
        } catch {
            errored = true
            override = nil
            log("MLX error while tuning, keeping the incumbent: \(error)")
            return nil
        }
    }

    /// Wall time of one dependent chain of the calls of `ins` (each call's input gets the
    /// previous output times 1e-30 added, so the GPU runs them one after another as the
    /// layers of a decode step do).
    private static func chain(
        _ t: Inkling2ExpertTune, _ ins: [Inputs], rows: Int, tiny: MLXArray
    ) -> Double? {
        if errored { return nil }
        do {
            return try MLX.withError { _ in timedChain(t, ins, rows: rows, tiny: tiny) }
        } catch {
            errored = true
            override = nil
            log("MLX error while timing, keeping the incumbent: \(error)")
            return nil
        }
    }

    private static func timedChain(
        _ t: Inkling2ExpertTune, _ ins: [Inputs], rows: Int, tiny: MLXArray
    ) -> Double? {
        let t0 = now()
        var carry: MLXArray?
        for i in ins {
            let xin = carry.map { i.x + $0 } ?? i.x
            override = t
            let o = Inkling2Kernels.expertsUpDown(
                xin, indices: i.idx, gateUp: i.c.gateUp, down: i.c.down, gateCap: i.c.gateCap,
                upCap: i.c.upCap)
            override = nil
            guard let o else { return nil }
            carry = o[0 ..< rows] * tiny
        }
        guard let last = carry else { return nil }
        eval(last)
        return now() - t0
    }

    private static func median(_ v: [Double]) -> Double {
        let s = v.sorted()
        return s[s.count / 2]
    }

    private struct Verdict {
        var adopt = false
        var exact = true
        var ratio = 1.0
        var wins = 0
        var rounds = 0
    }

    /// Bit-check `cand` against `refs`, then time it against `best` over `nRounds` paired
    /// rounds (alternating order). `adopt` only by the margin rule.
    private static func contest(
        best: Inkling2ExpertTune, cand: Inkling2ExpertTune, rows: Int, verify: [Inputs],
        refs: [Data], timed: [Inputs], tiny: MLXArray, nRounds: Int, minWins: Int,
        stopAt: Double, skipVerify: Bool = false
    ) -> Verdict {
        var v = Verdict()
        if !skipVerify {
            guard let outs = outputs(cand, verify), outs.count == refs.count else {
                v.exact = false
                return v
            }
            for (a, b) in zip(outs, refs) where a != b {
                v.exact = false
                return v
            }
        }
        // Prime both (compile, caches) outside the timed rounds.
        guard chain(best, timed, rows: rows, tiny: tiny) != nil,
            chain(cand, timed, rows: rows, tiny: tiny) != nil
        else { return v }
        var ratios: [Double] = []
        for round in 0 ..< nRounds {
            if now() > stopAt { return v }
            let first = round % 2 == 0
            guard
                let a = chain(first ? best : cand, timed, rows: rows, tiny: tiny),
                let b = chain(first ? cand : best, timed, rows: rows, tiny: tiny)
            else { return v }
            let (tb, tc) = first ? (a, b) : (b, a)
            ratios.append(tc / tb)
            if tc < tb { v.wins += 1 }
            // A candidate that lost every one of its first three rounds cannot win.
            if round == 2 && v.wins == 0 { v.rounds = ratios.count; v.ratio = median(ratios); return v }
        }
        v.rounds = ratios.count
        v.ratio = median(ratios)
        v.adopt = v.rounds == nRounds && v.ratio <= maxRatio && v.wins >= minWins
        return v
    }

    // MARK: Entry

    static func run(_ model: Inkling2Model, dtype: DType) {
        guard enabled, Inkling2Kernels.active, table.isEmpty else { return }
        let start = now()
        let hidden = model.model.configuration.hiddenSize
        var cases: [Case] = []
        for (li, layer) in model.model.layers.enumerated() {
            guard let gu = Inkling2Kernels.weights(of: layer.mlp.experts.gateUp),
                let dn = Inkling2Kernels.weights(of: layer.mlp.experts.down),
                Inkling2Kernels.covers(
                    rows: 3, topK: layer.mlp.router.topK, hidden: hidden, dtype: dtype,
                    gateUp: gu, down: dn),
                layer.mlp.gateSoftcap.isFinite, layer.mlp.upSoftcap.isFinite
            else { continue }
            cases.append(
                Case(
                    layer: li, gateUp: gu, down: dn, gateCap: layer.mlp.gateSoftcap,
                    upCap: layer.mlp.upSoftcap, topK: layer.mlp.router.topK))
        }
        guard !cases.isEmpty else { return }
        // Layers spread across the depth (formats and cold weights as in a real step).
        let n = min(maxLayers, cases.count)
        let picked = (0 ..< n).map { cases[$0 * cases.count / n] }
        let hasMX = picked.contains { $0.gateUp.format == .mxfp8 || $0.down.format == .mxfp8 }
        let tiny = MLXArray(Float(1e-30)).asType(dtype)
        let incumbent = Inkling2ExpertTune.incumbent

        var chosen: [Int: Inkling2ExpertTune] = [:]
        var lines: [String] = []
        var rejected = 0
        var tried = 0

        for rows in 1 ... 3 {
            let scenarios = rows == 1 ? [0, 3] : [0, 1, 2]
            var verify: [Inputs] = []
            for c in picked {
                for s in scenarios {
                    verify.append(inputs(c, rows: rows, scenario: s, hidden: hidden, dtype: dtype))
                }
            }
            let timed = Array(
                verify.filter { v in
                    picked.prefix(timedLayers).contains { $0.layer == v.c.layer }
                })
            guard let refs = outputs(incumbent, verify) else { if errored { break }; continue }

            // Candidate mutations, applied to the current best one at a time (greedy).
            // Only values the shipped kernels already compile and run: RU=2 was the default of
            // earlier graded entries, MXFP8 prefetch 0 and 1 are today's down and up defaults,
            // and the threadgroup size is a launch parameter (no new pipeline). Other knob
            // values (NVFP4 prefetch, multi-pair options, rd, v1, gru) are left out because no
            // official run is known to have compiled them.
            var muts: [(String, (inout Inkling2ExpertTune) -> Void)] = []
            if rows == 1 {
                muts.append(("ru=2", { $0.ru = 2 }))
            } else {
                for tg in [64, 128] { muts.append(("upTG=\(tg)", { $0.upThreads = tg })) }
                for tg in [64, 128] { muts.append(("dnTG=\(tg)", { $0.downThreads = tg })) }
                if hasMX {
                    for p in 0 ... 1 {
                        muts.append(("mxUpPF=\(p)", { $0.mxUpPF = p }))
                        muts.append(("mxDnPF=\(p)", { $0.mxDownPF = p }))
                    }
                }
            }

            var best = incumbent
            for (name, mutate) in muts {
                var cand = best
                mutate(&cand)
                if cand == best { continue }
                if errored { break }
                if now() - start > exploreBudget { lines.append("rows=\(rows) budget reached"); break }
                tried += 1
                let v = contest(
                    best: best, cand: cand, rows: rows, verify: verify, refs: refs, timed: timed,
                    tiny: tiny, nRounds: rounds, minWins: minWins, stopAt: start + hardBudget)
                if !v.exact {
                    rejected += 1
                    lines.append("rows=\(rows) \(name): REJECTED (not bit-identical)")
                } else {
                    lines.append(
                        String(
                            format: "rows=%d %@: ratio %.3f wins %d/%d%@", rows, name, v.ratio,
                            v.wins, v.rounds, v.adopt ? " ADOPT" : ""))
                }
                if v.adopt { best = cand }
            }

            guard best != incumbent, !errored else { continue }
            // Confirm the composite against the original incumbent with a stricter round count.
            let v = contest(
                best: incumbent, cand: best, rows: rows, verify: verify, refs: refs,
                timed: timed, tiny: tiny, nRounds: confirmRounds, minWins: confirmWins,
                stopAt: start + hardBudget)
            lines.append(
                String(
                    format: "rows=%d confirm: ratio %.3f wins %d/%d -> %@", rows, v.ratio,
                    v.wins, v.rounds, v.adopt && v.exact ? "KEEP" : "incumbent"))
            if v.adopt && v.exact { chosen[rows] = best }
        }

        table = errored ? [:] : chosen
        Memory.clearCache()
        let ms = (now() - start) * 1000
        log(
            String(
                format: "%d layers, %d candidates, %d rejected, %.0f ms; chosen: %@", picked.count,
                tried, rejected, ms,
                table.isEmpty
                    ? "none (incumbent)"
                    : table.sorted { $0.key < $1.key }.map { "rows=\($0.key) \($0.value.description)" }
                        .joined(separator: " | ")))
        for l in lines { log(l) }
    }
}
