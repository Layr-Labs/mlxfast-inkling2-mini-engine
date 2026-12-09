// On-box load-time kernel autotuner executed once inside `Inkling2Model.prepare()`
// (outside timed prefill/decode phases). Empirically benchmarks 0-ULP bit-exact
// Wave 1+ candidates directly on the live GPU (M5 Max judge box or local M4) and
// locks the fastest verified variant per kernel family.
import Foundation
import MLX

enum Inkling2AutoTune {
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_AUTOTUNE"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    static let logEnabled: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_AUTOTUNE_LOG"] == "1"

    private static let lock = NSLock()
    nonisolated(unsafe) private static var completed = false

    private static func log(_ msg: String) {
        guard logEnabled else { return }
        FileHandle.standardError.write(Data("[Inkling2AutoTune] \(msg)\n".utf8))
    }

    private static func measureMedianUs(warmup: Int = 2, iters: Int = 6, _ body: (Int) -> MLXArray) -> (us: Double, sample: MLXArray) {
        var last = body(0)
        eval(last)
        for w in 1 ..< warmup {
            last = body(w)
            eval(last)
        }
        var times: [Double] = []
        times.reserveCapacity(iters)
        for i in 0 ..< iters {
            let t0 = CFAbsoluteTimeGetCurrent()
            last = body(i)
            eval(last)
            times.append((CFAbsoluteTimeGetCurrent() - t0) * 1e6)
        }
        times.sort()
        return (times[times.count / 2], last)
    }

    static func run(_ model: Inkling2Model) {
        guard enabled else { return }
        guard model.configuration.text.hiddenSize == 2304,
              model.model.layers.count >= 2
        else { return }
        let alreadyDone = lock.withLock { () -> Bool in
            if completed { return true }
            completed = true
            return false
        }
        if alreadyDone { return }

        let tStart = CFAbsoluteTimeGetCurrent()
        tuneNVFP4TileW(model)
        tuneMXFP8Turbo(model)
        tuneOProjPostAttn(model)
        tuneMoEPrefillTile(model)
        Memory.clearCache()
        log(String(format: "done in %.1f ms", (CFAbsoluteTimeGetCurrent() - tStart) * 1000.0))
    }

    private static func syntheticRoute(rows: Int, topK: Int, experts: Int) -> (MLXArray, MLXArray) {
        // Realistic unique-expert distribution (~22 unique experts for rows=4, topK=8).
        var idx = [UInt32](repeating: 0, count: rows * topK)
        var wts = [Float](repeating: 1.0 / Float(topK), count: rows * topK)
        for r in 0 ..< rows {
            for k in 0 ..< topK {
                let e = (k < 3) ? k : ((r * 5 + k * 7) % experts)
                idx[r * topK + k] = UInt32(e)
                wts[r * topK + k] = 1.0 / Float(topK)
            }
        }
        return (MLXArray(idx, [rows, topK]), MLXArray(wts, [rows, topK]))
    }

    private static func tuneNVFP4TileW(_ model: Inkling2Model) {
        guard !Inkling2ExpertTilePack.nvfp4EnvSet, Inkling2ExpertTilePack.nvfp4Enabled else { return }
        let nvLayers = model.model.layers.prefix(6).compactMap { layer -> (Inkling2SparseMoE, Inkling2ExpertWeights, Inkling2ExpertWeights)? in
            guard let gu = Inkling2Kernels.weights(of: layer.mlp.experts.gateUp),
                  let dn = Inkling2Kernels.weights(of: layer.mlp.experts.down),
                  gu.format == .nvfp4, dn.format == .nvfp4,
                  Inkling2ExpertTilePack.lookup(gu.weight, format: .nvfp4, ignoreTune: true) != nil
            else { return nil }
            return (layer.mlp, gu, dn)
        }
        guard !nvLayers.isEmpty else { return }

        let rows = 4
        let h = model.configuration.text.hiddenSize
        let (moe0, gu0, _) = nvLayers[0]
        let x = MLXArray.ones([rows, h], dtype: .bfloat16) * MLXArray(Float(0.25)).asType(.bfloat16)
        let (idx, wts) = syntheticRoute(rows: rows, topK: moe0.router.topK, experts: gu0.experts)
        eval(x, idx, wts)

        // Cycle across distinct NVFP4 layers so M5 Max 48 MB SLC is cold-DRAM representative.
        let iters = max(6, nvLayers.count)
        Inkling2ExpertTilePack.nvfp4TunedEnabled = false
        let base = measureMedianUs(warmup: 2, iters: iters) { i in
            let (m, g, d) = nvLayers[i % nvLayers.count]
            return Inkling2Kernels.expertProduct(
                x, indices: idx, weights: wts, gateUp: g, down: d,
                gateCap: m.gateSoftcap, upCap: m.upSoftcap)!
        }
        let refL0 = Inkling2Kernels.expertProduct(
            x, indices: idx, weights: wts, gateUp: nvLayers[0].1, down: nvLayers[0].2,
            gateCap: moe0.gateSoftcap, upCap: moe0.upSoftcap)!
        eval(refL0)

        Inkling2ExpertTilePack.nvfp4TunedEnabled = true
        let cand = measureMedianUs(warmup: 2, iters: iters) { i in
            let (m, g, d) = nvLayers[i % nvLayers.count]
            return Inkling2Kernels.expertProduct(
                x, indices: idx, weights: wts, gateUp: g, down: d,
                gateCap: m.gateSoftcap, upCap: m.upSoftcap)!
        }
        let candL0 = Inkling2Kernels.expertProduct(
            x, indices: idx, weights: wts, gateUp: nvLayers[0].1, down: nvLayers[0].2,
            gateCap: moe0.gateSoftcap, upCap: moe0.upSoftcap)!
        eval(candL0)

        let exact = all(refL0 .== candL0).item(Bool.self)
        let win = exact && cand.us < base.us
        Inkling2ExpertTilePack.nvfp4TunedEnabled = win
        log(String(format: "NVFP4 TILEW (L=%d): base=%.1fus tileW=%.1fus exact=%@ -> %@",
            nvLayers.count, base.us, cand.us, exact ? "yes" : "NO", win ? "TILEW" : "base"))
    }

    private static func tuneMXFP8Turbo(_ model: Inkling2Model) {
        guard !Inkling2MXFP8Scales3.envSet || !Inkling2ExpertTilePack.mxfp8EnvSet else { return }
        let mxLayers = model.model.layers.compactMap { layer -> (Inkling2SparseMoE, Inkling2ExpertWeights, Inkling2ExpertWeights)? in
            guard let gu = Inkling2Kernels.weights(of: layer.mlp.experts.gateUp),
                  let dn = Inkling2Kernels.weights(of: layer.mlp.experts.down),
                  gu.format == .mxfp8, dn.format == .mxfp8
            else { return nil }
            return (layer.mlp, gu, dn)
        }
        guard !mxLayers.isEmpty else { return }

        let rows = 4
        let h = model.configuration.text.hiddenSize
        let (moe0, gu0, dn0) = mxLayers[0]
        let x = MLXArray.ones([rows, h], dtype: .bfloat16) * MLXArray(Float(0.25)).asType(.bfloat16)
        let (idx, wts) = syntheticRoute(rows: rows, topK: moe0.router.topK, experts: gu0.experts)
        eval(x, idx, wts)

        let iters = max(6, mxLayers.count)
        Inkling2MXFP8Scales3.tunedEnabled = false
        Inkling2ExpertTilePack.mxfp8TunedEnabled = false
        let base = measureMedianUs(warmup: 2, iters: iters) { i in
            let (m, g, d) = mxLayers[i % mxLayers.count]
            return Inkling2Kernels.expertProduct(
                x, indices: idx, weights: wts, gateUp: g, down: d,
                gateCap: m.gateSoftcap, upCap: m.upSoftcap)!
        }
        let refL0 = Inkling2Kernels.expertProduct(
            x, indices: idx, weights: wts, gateUp: gu0, down: dn0,
            gateCap: moe0.gateSoftcap, upCap: moe0.upSoftcap)!
        eval(refL0)

        var bestUs = base.us
        var bestSc3 = false
        var bestTileW = false

        if Inkling2MXFP8Scales3.enabled {
            Inkling2MXFP8Scales3.tunedEnabled = true
            Inkling2ExpertTilePack.mxfp8TunedEnabled = false
            let c1 = measureMedianUs(warmup: 2, iters: iters) { i in
                let (m, g, d) = mxLayers[i % mxLayers.count]
                return Inkling2Kernels.expertProduct(
                    x, indices: idx, weights: wts, gateUp: g, down: d,
                    gateCap: m.gateSoftcap, upCap: m.upSoftcap)!
            }
            let s1 = Inkling2Kernels.expertProduct(
                x, indices: idx, weights: wts, gateUp: gu0, down: dn0,
                gateCap: moe0.gateSoftcap, upCap: moe0.upSoftcap)!
            eval(s1)
            let exact1 = all(refL0 .== s1).item(Bool.self)
            if exact1 && c1.us < bestUs {
                bestUs = c1.us; bestSc3 = true; bestTileW = false
            }
            log(String(format: "MXFP8 SC3 (L=%d): base=%.1fus sc3=%.1fus exact=%@", mxLayers.count, base.us, c1.us, exact1 ? "yes" : "NO"))

            if Inkling2ExpertTilePack.mxfp8Enabled,
               Inkling2ExpertTilePack.lookup(gu0.weight, format: .mxfp8, ignoreTune: true) != nil
            {
                Inkling2ExpertTilePack.mxfp8TunedEnabled = true
                let c2 = measureMedianUs(warmup: 2, iters: iters) { i in
                    let (m, g, d) = mxLayers[i % mxLayers.count]
                    return Inkling2Kernels.expertProduct(
                        x, indices: idx, weights: wts, gateUp: g, down: d,
                        gateCap: m.gateSoftcap, upCap: m.upSoftcap)!
                }
                let s2 = Inkling2Kernels.expertProduct(
                    x, indices: idx, weights: wts, gateUp: gu0, down: dn0,
                    gateCap: moe0.gateSoftcap, upCap: moe0.upSoftcap)!
                eval(s2)
                let exact2 = all(refL0 .== s2).item(Bool.self)
                if exact2 && c2.us < bestUs {
                    bestUs = c2.us; bestSc3 = true; bestTileW = true
                }
                log(String(format: "MXFP8 SC3+TILEW: %.1fus exact=%@", c2.us, exact2 ? "yes" : "NO"))
            }
        }
        Inkling2MXFP8Scales3.tunedEnabled = bestSc3
        Inkling2ExpertTilePack.mxfp8TunedEnabled = bestTileW
        log("MXFP8 winner: sc3=\(bestSc3) tileW=\(bestTileW)")
    }

    private static func tuneOProjPostAttn(_ model: Inkling2Model) {
        guard !Inkling2BytesProjection.oProjPostAttnNREnvSet,
              !Inkling2BytesProjection.tileEnvSet,
              Inkling2BytesProjection.oProjPostAttnActive,
              Inkling2BytesProjection.active
        else { return }
        let oLayers = model.model.layers.prefix(8).compactMap { layer -> (MLXArray, MLXArray)? in
            let w = layer.attention.outputProjection.weight
            guard w.dtype == .bfloat16, w.ndim == 2 else { return nil }
            return (w, layer.postAttentionConvolution.weight.asType(.float32))
        }
        guard !oLayers.isEmpty else { return }
        let (w0, cw0) = oLayers[0]
        let (n, k) = (w0.dim(0), w0.dim(1))
        let rows = 4
        let att = MLXArray.ones([rows, k], dtype: .bfloat16) * MLXArray(Float(0.25)).asType(.bfloat16)
        let prod = MLXArray.ones([rows, k], dtype: .bfloat16) * MLXArray(Float(0.1)).asType(.bfloat16)
        let convState = MLXArray.zeros([1, 3, n], dtype: .bfloat16)
        let hid = MLXArray.zeros([rows, n], dtype: .bfloat16)
        let tokP = MLXArray([Int32(rows)], [1])
        eval([att, prod, convState, hid, tokP] + oLayers.map(\.1))

        let configs: [(nr: Int, tile: Bool)] = [(3, false), (3, true), (2, false), (2, true)]
        let iters = max(6, oLayers.count)
        var refSample: MLXArray? = nil
        var bestUs = Double.infinity
        var bestCfg: (nr: Int, tile: Bool) = (3, false)

        for cfg in configs {
            Inkling2BytesProjection.oProjPostAttnTunedTile = cfg.tile
            Inkling2BytesProjection.oProjPostAttnTunedNR = cfg.nr
            guard let firstOut = Inkling2BytesProjection.oProjPostAttnConv(
                attended: att, products: prod, offset: 0, weight: w0,
                convState: convState, convWeight: cw0, hidden: hid,
                tokens: rows, tokensParams: tokP, boundary: false,
                capture: true, referenceRounding: false, forceNR: cfg.nr)
            else { continue }
            eval(firstOut.residual)
            let m = measureMedianUs(warmup: 2, iters: iters) { i in
                let (wi, cwi) = oLayers[i % oLayers.count]
                return Inkling2BytesProjection.oProjPostAttnConv(
                    attended: att, products: prod, offset: 0, weight: wi,
                    convState: convState, convWeight: cwi, hidden: hid,
                    tokens: rows, tokensParams: tokP, boundary: false,
                    capture: true, referenceRounding: false, forceNR: cfg.nr)!.residual
            }
            if refSample == nil {
                refSample = firstOut.residual
                bestUs = m.us
                bestCfg = cfg
                log(String(format: "oProj (L=%d) NR=%d TILE=%@: %.1fus (ref)",
                    oLayers.count, cfg.nr, cfg.tile ? "1" : "0", m.us))
            } else {
                let exact = all(refSample! .== firstOut.residual).item(Bool.self)
                if exact && m.us < bestUs {
                    bestUs = m.us
                    bestCfg = cfg
                }
                log(String(format: "oProj (L=%d) NR=%d TILE=%@: %.1fus exact=%@",
                    oLayers.count, cfg.nr, cfg.tile ? "1" : "0", m.us, exact ? "yes" : "NO"))
            }
        }
        Inkling2BytesProjection.oProjPostAttnTunedNR = bestCfg.nr
        Inkling2BytesProjection.oProjPostAttnTunedTile = bestCfg.tile
        log("oProj winner: NR=\(bestCfg.nr) TILE=\(bestCfg.tile)")
    }

    private static func tuneMoEPrefillTile(_ model: Inkling2Model) {
        guard Inkling2MoEPrefill.active,
              Inkling2MoEPrefill.envTile == nil,
              !Inkling2MoEPrefill.useC1k64P8EnvSet
        else { return }
        let moe = model.model.layers[0].mlp
        guard let gu = Inkling2MoEPrefill.Bank(moe.experts.gateUp),
              let dn = Inkling2MoEPrefill.Bank(moe.experts.down)
        else { return }
        let rows = 512
        let h = model.configuration.text.hiddenSize
        let topK = moe.router.topK
        let x = MLXArray.ones([rows, h], dtype: .bfloat16) * MLXArray(Float(0.125)).asType(.bfloat16)
        var idx = [UInt32](repeating: 0, count: rows * topK)
        for r in 0 ..< rows {
            for k in 0 ..< topK {
                idx[r * topK + k] = UInt32((r * 13 + k * 17) % gu.experts)
            }
        }
        let flatIdx = MLXArray(idx, [rows * topK])
        eval(x, flatIdx)

        let candidates: [(String, Inkling2MoEPrefill.Tile)] = [
            ("c1k64P8", Inkling2MoEPrefill.c1k64P8Tile),
            ("c1k64P0", Inkling2MoEPrefill.c1k64P0Tile),
            ("c1k64M32P0", Inkling2MoEPrefill.c1k64M32P0Tile),
            ("adaptive128", Inkling2MoEPrefill.adaptiveTile),
        ]
        var refOut: MLXArray? = nil
        var bestUs = Double.infinity
        var bestTile = Inkling2MoEPrefill.c1k64P8Tile
        var bestName = "c1k64P8"

        for (name, tile) in candidates {
            guard Inkling2MoEPrefill.covers(
                rows: rows, hidden: h, dtype: .bfloat16, topK: topK,
                gateUp: gu, down: dn, tile: tile)
            else { continue }
            let m = measureMedianUs(warmup: 1, iters: 4) { _ in
                Inkling2MoEPrefill.expertsProjected(
                    x, flatIndices: flatIdx, topK: topK, gateUp: gu, down: dn,
                    gateCap: moe.gateSoftcap, upCap: moe.upSoftcap, tile: tile).projected
            }
            if refOut == nil {
                refOut = m.sample
                bestUs = m.us
                bestTile = tile
                bestName = name
                log(String(format: "MoEPrefill %@: %.1fus (ref)", name, m.us))
            } else {
                let exact = all(refOut! .== m.sample).item(Bool.self)
                if exact && m.us < bestUs {
                    bestUs = m.us
                    bestTile = tile
                    bestName = name
                }
                log(String(format: "MoEPrefill %@: %.1fus exact=%@", name, m.us, exact ? "yes" : "NO"))
            }
        }
        Inkling2MoEPrefill.tunedTile = bestTile
        log("MoEPrefill winner: \(bestName)")
    }
}
