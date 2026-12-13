// Inkling 2 routed experts for prefill on the M5 neural accelerators.
// Reference: transformers PR 51050 `Inkling2LoopExperts` (Apache-2.0).
import Cmlx
import Foundation
import MLX

/// Prefill experts as grouped GEMMs on the M5 neural accelerators.
///
/// A plan groups the (token, slot) pairs by expert into tiles of at most
/// `Tile.rows` pairs. Gate/up reads each pair's token row by index and applies
/// the softcapped SwiGLU in its epilogue; down writes each pair's row; the
/// combine sums a token's rows times their route weights in FP32 in ascending
/// expert order (the reference's `index_add_` order) and rounds to BF16.
///
/// Weights are dequantized exactly to BF16 tiles (E2M1 x E4M3 and E4M3 x E8M0
/// products are representable); the NVFP4 per-expert global scale multiplies
/// the FP32 accumulator before the BF16 rounding. A pair's result depends only
/// on its own token row and expert, so outputs do not change with chunking or
/// with the other tokens of the call. Not bit-equal to the sorted
/// `gather_qmm` route, which folds the global scale into BF16 weights.
/// `DARKBLOOM_INKLING2_PREFILL_OPT` (default `24`): 8=attnReg8, 16=attnOgateLut.
/// `DARKBLOOM_INKLING2_PREFILL_FUSE` (default `1`): 1=postAttn+mlpMix.
/// `DARKBLOOM_INKLING2_PREFILL_REGNAX_OPT` (default `3`): 1=fast RegNax deq+hoist, 2=uint4 8-wide combine (0-ULP).
/// `DARKBLOOM_INKLING2_PREFILL_CTRL_OPT` (default `1`): 1=0-ULP fused attnMixGate3Factored.
enum Inkling2PrefillOpt {
    private static func envInt(_ key: String, default fallback: Int) -> Int {
        ProcessInfo.processInfo.environment[key]
            .flatMap { Int($0.trimmingCharacters(in: .whitespacesAndNewlines)) } ?? fallback
    }

    static let envMask: Int = envInt("DARKBLOOM_INKLING2_PREFILL_OPT", default: 24)
    @TaskLocal static var override: Int? = nil
    static var mask: Int { override ?? envMask }
    static var prefillAttnReg8: Bool { (mask & 8) != 0 }
    static var prefillAttnOgateLut: Bool { (mask & 16) != 0 }

    static let fuseEnvMask: Int = envInt("DARKBLOOM_INKLING2_PREFILL_FUSE", default: 1)
    @TaskLocal static var fuseOverride: Int? = nil
    static var fuseMask: Int { fuseOverride ?? fuseEnvMask }
    static var fusePostAttnMlp: Bool { (fuseMask & 1) != 0 }

    private static let d71Enabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_D7_1"] != "0"
    private static let d74Enabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_D7_4"] != "0"
    static let d75Enabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_D7_5"] != "0"
    static let regNaxOpt: Int = envInt(
        "DARKBLOOM_INKLING2_PREFILL_REGNAX_OPT", default: d71Enabled ? 3 : 0)
    static let ctrlOpt: Int = envInt(
        "DARKBLOOM_INKLING2_PREFILL_CTRL_OPT", default: d71Enabled ? 1 : 0)
    /// `DARKBLOOM_INKLING2_PF_RES16=0` keeps the FP32 residual plane from the fused post-attention
    /// kernels to the uint4 combine. Default on: a BF16 conv plane; the combine rebuilds the residual (0-ULP).
    static let pfRes16: Bool = envInt("DARKBLOOM_INKLING2_PF_RES16", default: 1) != 0
        && (regNaxOpt & 2) != 0 && Inkling2MoEPrefill.postMLPFuseEnabled
    /// `DARKBLOOM_INKLING2_MOE_PREFILL_OPT` bitmask (default `20` = `PLAN_HYBRID32 | MX_BK64`):
    /// - `1`: `INLINE_RAW` (single-loop inline raw fallback, fixes outlined-lambda `alloca 57->22` spill).
    /// - `2`: `PLAN_CONTIG` (4-tier expert-contiguous LPT `ADAPT=2` + interleaved `flag=1/2` `nt=4*xblk+{0,1}/{2,3}`).
    /// - `4`: `PLAN_HYBRID32` (expert-contiguous LPT `ADAPT=3`: `>48 -> 2x2`, `33..48 -> lockstep 1x4 32+(1..16)`).
    /// - `8`: `CB5_RANK` (5-bit E4M3 rank-codebook NVFP4 scale packing, `D<=64`, `tg_sc[64]` BF16 LUT, `DIRECT_RANK` for `D<=32`).
    /// - `16`: `MX_BK64` (`BK=64` NAX loop for `regNaxMXFP8` over unchanged `584 u4` chunks).
    /// - `32`: `ACT_ALU` (bypass 512 KiB `activationFactors` L2-thrashing LUT, exact `0-ULP` ALU SwiGLU).
    static let moePrefillOpt: Int = envInt("DARKBLOOM_INKLING2_MOE_PREFILL_OPT", default: 20)
    /// `DARKBLOOM_INKLING2_MOE_GATHER_REG` (default `2` when `D7_4 != 0`, else `0` = baseline `runGatherX`):
    /// - `1`: zero-`tgX` register-direct indexed gather (`BK=32` NAX `aCT+wCT`) on NVFP4 & MXFP8 `UP` (skips `runGatherX`).
    /// - `2`: zero-`tgX` register-direct indexed gather (`BK=16` NAX `aCT+wCT`, lower GPR pressure) on NVFP4 & MXFP8 `UP`.
    /// - `3`: zero-`tgX` register-direct indexed gather (`BK=32`) on NVFP4 `UP` only (keeps `runGatherX` + `BK=64` on MXFP8).
    /// - `4`: zero-`tgX` register-direct indexed gather (`BK=16`) on NVFP4 `UP` only (keeps `runGatherX` + `BK=64` on MXFP8).
    static let registerUnpackMask = envInt("DARKBLOOM_INKLING2_NV_REGISTER_UNPACK", default: d75Enabled ? 3 : 0)
    /// `DARKBLOOM_INKLING2_NV_UNPACK_12OP=0` disables 12-op shared-bias NVFP4 register unpack in `dec_w_bitf8` (`0-ULP`, default ON).
    static let nvUnpack12Op: Bool = envInt("DARKBLOOM_INKLING2_NV_UNPACK_12OP", default: 1) != 0
    /// `DARKBLOOM_INKLING2_NV_UNPACK_BITREV=0` disables 7-op `reverse_bits` NVFP4 register unpack in `regNaxNVFP4` (`0-ULP`, `0 B` extra RAM, default ON).
    static let nvUnpackBitrev: Bool = envInt("DARKBLOOM_INKLING2_NV_UNPACK_BITREV", default: 1) != 0
    /// `DARKBLOOM_INKLING2_NV_NARROW_MUL=0` disables narrow `half2` NVFP4 weight-scale multiply (`h * half2(s * 128)` + epilogue `inv * 128.0f`, `0-ULP`, default ON).
    static let nvNarrowMul: Bool = envInt("DARKBLOOM_INKLING2_NV_NARROW_MUL", default: 1) != 0

    static let moeGatherReg: Int = envInt("DARKBLOOM_INKLING2_MOE_GATHER_REG", default: d74Enabled ? 2 : 0)
    /// `DARKBLOOM_INKLING2_MOE_DOWN_BK` (default `316` when `D7_4 != 0`, else `0` = baseline `BK=64` `tX0` on `DOWN`):
    /// - `16` / `32`: contiguous `aCT+wCT` `BK=16` / `BK=32` on NVFP4 & MXFP8 `DOWN` (`lambdas=0`, `other_allocas=0`).
    /// - `116` / `132`: `tX0.slice<16|32>+wCT` on NVFP4 & MXFP8 `DOWN` (`0` `aCT`/`ao` regs, `-24/-16` GPRs vs `BK=64`).
    /// - `216` / `232`: `tX0.slice<16|32>+wCT` on NVFP4 `DOWN` only (keeps `MX_BK64` on MXFP8 `DOWN`).
    /// - `316`: contiguous `aCT+wCT` `BK=16` on NVFP4 `DOWN` only (keeps `MX_BK64` on MXFP8 `DOWN`).
    static let moeDownBK: Int = envInt("DARKBLOOM_INKLING2_MOE_DOWN_BK", default: d74Enabled ? 316 : 0)
    /// `DARKBLOOM_INKLING2_MOE_BK16_TIGHT` (default `1` when `D7_4 != 0`, else `0`):
    /// - `1`: mid-`r` deferred weight prefetch + split `s01`/`s23` shuffle (`-6..-8` live GPRs in `GATHER_BK > 0`).
    /// - `2`: `TIGHT=1` + dual-`16x32x16` (`aCT16` shared across `cT0`/`cT1` for `M0=32`, `-10..-12` live GPRs in `BK=16` `aCT`).
    static let moeBK16Tight: Int = envInt("DARKBLOOM_INKLING2_MOE_BK16_TIGHT", default: d74Enabled ? 1 : 0)
    /// `DARKBLOOM_INKLING2_MOE_BK16_TIGHT_UP` (default `2` when `D7_4 != 0` and `MOE_BK16_TIGHT` is unset, else `moeBK16Tight`):
    /// uses `DUAL16` (`TIGHT=2`) on `UP` (`K=2304, N=2304`) while keeping `TIGHT=1` on `DOWN`.
    static let moeBK16TightUp: Int = {
        if ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_BK16_TIGHT_UP"] != nil {
            return envInt("DARKBLOOM_INKLING2_MOE_BK16_TIGHT_UP", default: moeBK16Tight)
        }
        if ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_BK16_TIGHT"] != nil {
            return moeBK16Tight
        }
        return d74Enabled ? 2 : 0
    }()
    static let moeUpGridXY: Bool = envInt("DARKBLOOM_INKLING2_MOE_UP_GRIDXY", default: d74Enabled ? 1 : 0) != 0
    static let moeDownGridXY: Bool = envInt("DARKBLOOM_INKLING2_MOE_DOWN_GRIDXY", default: 1) != 0
    /// `DARKBLOOM_INKLING2_MOE_PLAN_PAR` (default `0` = baseline 1-TG 1024t `planKernel`):
    /// - `1`: 1-TG 512t (16-SG) privatized histogram + register-cached `uint4` + zero-atomic Phase-3 scatter (`planFastKernel`).
    /// - `2`: router-epilogue per-TG histogram (`Inkling2ExactFP32`) + multi-TG zero-atomic parallel scatter (`planParKernel`).
    static let moePlanPar: Int = envInt("DARKBLOOM_INKLING2_MOE_PLAN_PAR", default: 0)
    /// `INK2_PRE_GRID_COMPACT` (`0|1|2`, default `0`): compact NVFP4 prefill launch grid over tile rows
    /// (`0` = full `maxTiles`, `1` = `ceil(maxTiles/2)` = 128 at T=512, `2` = `ceil(maxTiles*5/8)` = 160 at T=512;
    /// each TG loops `item += gridTiles` stopping on sentinel, 0-ULP exact, 0 B extra wired RAM).
    static let preGridCompactMode: Int = {
        let v = envInt("INK2_PRE_GRID_COMPACT", default: 0)
        return (0 ... 2).contains(v) ? v : 0
    }()
    /// `INK2_PRE_GRID_TILES` (`0` = off, `1...256`, default `176`): compact tile-row ratio `ceil(maxTiles * val / 256)`
    /// (exact tile rows at `T=512, maxTiles=256`, e.g. `160, 176, 184, 192, 208`; shares one PSO).
    static let preGridTilesNum: Int = {
        let v = envInt("INK2_PRE_GRID_TILES", default: 176)
        return (1 ... 256).contains(v) ? v : 0
    }()
    /// `INK2_PRE_GRID_TILES_DN` (default `160` when `INK2_PRE_GRID_TILES` is unset, else `preGridTilesNum`):
    /// compact tile-row ratio for NVFP4 `DOWN` (`160/256` saves tail launch overhead vs `176/256`).
    static let preGridTilesDn: Int = {
        if ProcessInfo.processInfo.environment["INK2_PRE_GRID_TILES_DN"] != nil {
            let v = envInt("INK2_PRE_GRID_TILES_DN", default: 160)
            return (1 ... 256).contains(v) ? v : 0
        }
        if ProcessInfo.processInfo.environment["INK2_PRE_GRID_TILES"] != nil {
            return preGridTilesNum
        }
        return 160
    }()
    /// `INK2_PRE_MX_GRID_COMPACT` (`0|1`, default `1`): also compact `regNaxMXFP8Kernel` (L20..L23)
    /// using the active NV ratio (or `160/256` if `INK2_PRE_GRID_TILES=0` and `INK2_PRE_MX_GRID_COMPACT=1`).
    static let preMxGridCompact: Bool = envInt("INK2_PRE_MX_GRID_COMPACT", default: 1) != 0
    /// `DARKBLOOM_INKLING2_PF_MX_DN_GT` (`0` = inherit, `1...256`, default `160`): compact tile-row ratio
    /// for MXFP8 `DOWN` (`160/256` gives exact 40-core waves for `colBand2`/`colBand3`).
    static let preMxGridTilesDn: Int = {
        if ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PF_MX_DN_GT"] != nil {
            let v = envInt("DARKBLOOM_INKLING2_PF_MX_DN_GT", default: 160)
            return (1 ... 256).contains(v) ? v : 0
        }
        if ProcessInfo.processInfo.environment["INK2_PRE_GRID_TILES"] != nil {
            return preGridTilesNum
        }
        return 160
    }()
    /// `DARKBLOOM_INKLING2_PF_DN_CB_NV` (`-1` = auto-tune via `prepareDownGrid`, `0` = `columnsFirst`,
    /// `1` = `tilesFirst`, `2`/`3`/`6`/`9` = `colBand2`/`3`/`6`/`9`).
    static let preDnColBandNV: Int = envInt("DARKBLOOM_INKLING2_PF_DN_CB_NV", default: -1)
    /// `DARKBLOOM_INKLING2_PF_DN_CB_MX` (`-1` = auto-tune via `prepareDownGrid`, `0` = `columnsFirst`,
    /// `1` = `tilesFirst`, `2`/`3`/`6`/`9` = `colBand2`/`3`/`6`/`9`).
    static let preDnColBandMX: Int = envInt("DARKBLOOM_INKLING2_PF_DN_CB_MX", default: -1)
    /// `DARKBLOOM_INKLING2_PF_DN_TUNE=0` disables boot-time `prepareDownGrid` traversal tune.
    static let preDnTune: Bool = envInt("DARKBLOOM_INKLING2_PF_DN_TUNE", default: 1) != 0
    /// `DARKBLOOM_INKLING2_PF_DN_TUNE_LOG=1` logs `prepareDownGrid` timing ratios to stderr.
    static let preDnTuneLog: Bool = envInt("DARKBLOOM_INKLING2_PF_DN_TUNE_LOG", default: 0) != 0
}

enum Inkling2MoEPrefill {
    static func envFlag(_ name: String) -> Bool {
        let raw = ProcessInfo.processInfo.environment[name]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }

    /// `DARKBLOOM_INKLING2_MOE_PREFILL=0` keeps the sorted `gather_qmm` route.
    static let enabled: Bool = envFlag("DARKBLOOM_INKLING2_MOE_PREFILL")

    /// `DARKBLOOM_INKLING2_MOE_POSTMLP_FUSE=0` keeps separate combine + post-MLP conv.
    static let postMLPFuseEnabled: Bool = envFlag("DARKBLOOM_INKLING2_MOE_POSTMLP_FUSE")
    static let packedSSMEnabled = (ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PACKED_PREFILL_SSM"] ?? "1") == "1"

    /// `DARKBLOOM_INKLING2_MOE_PREFILL_REGNAX=0` (or `DARKBLOOM_INKLING2_MOE_PREFILL_REG_NAX=0`)
    /// falls back to TG-staged `gemmKernel`.
    static let regNaxEnabled: Bool =
        envFlag("DARKBLOOM_INKLING2_MOE_PREFILL_REGNAX")
        && envFlag("DARKBLOOM_INKLING2_MOE_PREFILL_REG_NAX")
    @TaskLocal static var regNaxOverride: Bool? = nil
    static var regNaxActive: Bool {
        active && (regNaxOverride ?? regNaxEnabled) && tileOverride == nil && envTile == nil && envDownTile == nil
    }
    /// `0` (default) = ADAPT 1x4/2x2 + 3-bucket LPT (`xitem` W13, `xnt` W2, zero-IPF);
    /// `1` = fixed `2x4` (`xitem`) W13 + `2x2` (`xnt`) W2 (zero-IPF).
    static let regNaxMode: Int = {
        Int(ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_REGNAX_MODE"] ?? "") ?? 0
    }()

    /// `DARKBLOOM_INKLING2_PF_CLEAN_TILE=0` disables GPU-verified `gs`-appended per-`(expert, nt)`
    /// clean-tile hint in `regNaxNVFP4Kernel` and `wideStripV2` (`0-ULP`, default ON).
    static let pfCleanTile: Bool = envFlag("DARKBLOOM_INKLING2_PF_CLEAN_TILE")
    /// `DARKBLOOM_INKLING2_PF_WIDE_SPLIT=0` disables embedded-`sc5` split-occupancy `wideStripV2`
    /// (`narrow` `R=1..3` + `hot` `R=4..6`, `0-ULP`, boot-raced, default ON).
    static let pfWideSplit: Bool = envFlag("DARKBLOOM_INKLING2_PF_WIDE_SPLIT")
    /// `DARKBLOOM_INKLING2_PF_WIDE_SPLIT_MX=0` disables embedded-UE3 split-occupancy `wideStripMX`
    /// (`narrow` `R=1..3` + `hot` `R=4..6` for MXFP8 layers, `0-ULP`, boot-raced, default ON).
    static let pfWideSplitMX: Bool = envFlag("DARKBLOOM_INKLING2_PF_WIDE_SPLIT_MX")
    /// `DARKBLOOM_INKLING2_PF_WIDE_DBUF=0` reverts `wideStripV2`/`wideStripMX` to single-buffered `a`
    /// and `BM_UP=80 / BM_DN=96` (`hot` `R=4..6` without prefetch) for 0-ULP & prefill A/B (default ON).
    static let pfWideDbuf: Bool = envFlag("DARKBLOOM_INKLING2_PF_WIDE_DBUF")
    /// `DARKBLOOM_INKLING2_PF_WIDE_SPLIT_LOG=1` logs `prepareStrips` race medians to stderr.
    static let pfWideSplitLog: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PF_WIDE_SPLIT_LOG"] == "1"

    /// `DARKBLOOM_INKLING2_PREFILL_DEQ_FAST=0` keeps the original dequant-to-threadgroup code
    /// (`dequant8_nvfp4`, MXFP8 `store_one`). On (default): the same BF16 tile bits with fewer
    /// ALU ops per weight, enabled only after `deqFastSelfCheck` passes on this GPU.
    static let deqFastEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_DEQ_FAST")

    /// Default of `DARKBLOOM_INKLING2_PREFILL_MOE_EARLY_DEQ` (edit here to flip the default).
    static let earlyDeqDefault = 1
    /// `DARKBLOOM_INKLING2_PREFILL_MOE_EARLY_DEQ`: 0 = dequant after the single-buffer barrier
    /// (original), 1 = gate_up dequantizes the prefetched tile into registers before the
    /// barrier, 2 = gate_up and down. Only the wide NVFP4 paths (`EXACT_W32`, `EXACT_W32_2`)
    /// change; the same values reach the same threadgroup slots, so outputs are bit-identical.
    static let earlyDeqMode: Int = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_MOE_EARLY_DEQ"],
            let v = Int(raw.trimmingCharacters(in: .whitespaces)), (0 ... 2).contains(v)
        else { return earlyDeqDefault }
        return v
    }()

    /// Resolved once, at the first prefill GEMM; prints one stderr line.
    static let deqFast: Bool = {
        guard deqFastEnabled else {
            FileHandle.standardError.write(Data("deqfast off (env)\n".utf8))
            return false
        }
        let ok = deqFastSelfCheck()
        FileHandle.standardError.write(Data((ok ? "deqfast on\n" : "deqfast off (check failed)\n").utf8))
        return ok
    }()

    /// Runs the old and fast dequant on the GPU for every NVFP4 (E2M1 code x E4M3 scale byte)
    /// and MXFP8 (E4M3 code x E8M0 scale byte) pair, each code at every position of a unit,
    /// through `store_one` and (NVFP4) the wide `store32_off`, and compares the BF16 bits.
    /// The NVFP4 global scale is applied in the epilogue, not in the tile, so it is not an input.
    static func deqFastSelfCheck() -> Bool {
        let out = deqCheckKernel(
            [constants.bytes], template: [("T", DType.bfloat16)],
            grid: (65_536, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[65_536]], outputDTypes: [.uint32])[0]
        return out.max().item(UInt32.self) == 0
    }

    /// Test hook: overrides `enabled` for the current task.
    @TaskLocal static var override: Bool? = nil

    /// The kernels need the M5 neural accelerators.
    static var active: Bool {
        (override ?? enabled) && Inkling2PagedAttention.neuralAcceleratorsAvailable
    }

    /// Threadgroup tile of the grouped GEMMs.
    struct Tile: Hashable, Sendable {
        /// Pairs of one expert per tile.
        var rows = 128
        /// Output columns per tile.
        var columns = 64
        /// K per weight tile.
        var depth = 64
        /// Simdgroups along the rows and the columns.
        var rowGroups = 4
        var columnGroups = 2
        /// Padding of each weight-tile row in threadgroup memory (elements).
        /// `0` enables the bank-conflict-free XOR-swizzled 64-wide layout (`16.0 KiB` TG).
        var padding = 0
        /// Single-buffered threadgroup weight staging (halves TG memory for higher occupancy).
        var singleBuffered = false

        var threads: Int { 32 * rowGroups * columnGroups }

        var valid: Bool {
            rows % (16 * rowGroups) == 0 && columns % (32 * columnGroups) == 0
                && depth % 32 == 0 && depth >= 32 && padding % 8 == 0
                && threads <= 1024
                && (singleBuffered ? 1 : 2) * columns * (depth + padding) * 2 <= 32 * 1024
        }
    }

    /// Bench and test hook: overrides `defaultTile` for the current task.
    @TaskLocal static var tileOverride: Tile? = nil

    @TaskLocal static var useActivationFactors = true

    static func parseEnvTile(_ name: String) -> Tile? {
        let raw = ProcessInfo.processInfo.environment[name]
        let v = raw?.split(separator: ",").compactMap { Int($0) } ?? []
        guard v.count == 6 || v.count == 7 else { return nil }
        let tile = Tile(
            rows: v[0], columns: v[1], depth: v[2], rowGroups: v[3], columnGroups: v[4],
            padding: v[5], singleBuffered: v.count == 7 && v[6] != 0)
        return tile.valid ? tile : nil
    }

    /// Environment override from `DARKBLOOM_INKLING2_MOE_PREFILL_TILE` =
    /// `rows,columns,depth,rowGroups,columnGroups,padding`, when valid.
    static let envTile: Tile? = parseEnvTile("DARKBLOOM_INKLING2_MOE_PREFILL_TILE")
    /// Optional separate override for the down projection (`DARKBLOOM_INKLING2_MOE_PREFILL_DOWN_TILE`).
    static let envDownTile: Tile? = parseEnvTile("DARKBLOOM_INKLING2_MOE_PREFILL_DOWN_TILE")

    /// The tuned tile for large batches (> 48 avg pairs/expert), or `envTile`.
    static let defaultTile: Tile = envTile ?? Tile()

    /// Bank-conflict-free XOR-swizzled `BM = 128, BN = 64, BK = 64` tile (`4x2`
    /// simdgroups, `NT = 256`, `TM = 2`, `TN = 2`, `PAD = 0`, `16.0 KiB` TG mem exact,
    /// `80-82 GPR`, `0 B` spill on `applegpu_g17s`): cuts double-buffered weight SRAM
    /// from `20.0 KiB` (1 TG/core) to `16.0 KiB` (2 TGs/core = 2x occupancy) while
    /// preserving full `BM = 128` hot-expert reuse and peak 128 B/cycle TG bandwidth.
    static let adaptiveTile = Tile(
        rows: 128, columns: 64, depth: 64, rowGroups: 4, columnGroups: 2, padding: 0)

    /// Legacy `BM = 64` tile kept selectable via `DARKBLOOM_INKLING2_MOE_PREFILL_TILE`.
    static let smallTile = Tile(
        rows: 64, columns: 64, depth: 64, rowGroups: 4, columnGroups: 2, padding: 0)

    /// Single-buffered high-occupancy `c1k64_p8` tile (`64x64 k64 2x2 pad=8 SB`, `9.2 KiB` TG, 3 TG/core).
    static let c1k64P8Tile = Tile(
        rows: 64, columns: 64, depth: 64, rowGroups: 2, columnGroups: 2, padding: 8,
        singleBuffered: true)
    /// Single-buffered `k128_n32_4x1_p8` tile (`64x32 k128 4x1 pad=8 SB`, `8.7 KiB` TG, 3 TG/core, default UP).
    static let k128N32P8Tile = Tile(
        rows: 64, columns: 32, depth: 128, rowGroups: 4, columnGroups: 1, padding: 8,
        singleBuffered: true)
    /// Single-buffered `c1k128_p8` tile (`64x64 k128 2x2 pad=8 SB`, `17.4 KiB` TG, `EXACT_W32_2`, default DOWN).
    static let c1k128P8Tile = Tile(
        rows: 64, columns: 64, depth: 128, rowGroups: 2, columnGroups: 2, padding: 8,
        singleBuffered: true)
    /// `DARKBLOOM_INKLING2_MOE_USE_C1K64P8=0` reverts from `k128` defaults to `adaptiveTile` (default `1`).
    static let useC1k64P8: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_USE_C1K64P8"] != "0"

    /// `DARKBLOOM_INKLING2_MOE_WIDE32=0` disables 128-bit `uint4` (32-weight) NVFP4 loads (default `1`).
    static let wide32Enabled: Bool = envFlag("DARKBLOOM_INKLING2_MOE_WIDE32")
    @TaskLocal static var wide32Override: Bool? = nil
    static var wide32Active: Bool { wide32Override ?? wide32Enabled }

    /// `DARKBLOOM_INKLING2_MOE_VF1_KK16=1` uses `kk += 16` (`65 GPR`) in `vf == 1` (default `0`).
    static let vf1KK16Enabled: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_VF1_KK16"] == "1"
    @TaskLocal static var vf1KK16Override: Bool? = nil
    static var vf1KK16Active: Bool { vf1KK16Override ?? vf1KK16Enabled }

    /// Named prefill MoE presets (`DARKBLOOM_INKLING2_MOE_PREFILL_MODE` / `_DOWN_MODE`),
    /// plus custom `BM,BN,BK,WM,WN,PAD,SB` syntax.
    static func parseModeTile(_ raw: String?) -> Tile? {
        guard let s = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !s.isEmpty
        else { return nil }
        let t: Tile?
        switch s {
        case "base", "c1k64p8":
            t = c1k64P8Tile
        case "c1k128p8", "k128_2x2_p8":
            t = c1k128P8Tile
        case "k128_2x2_swiz", "c1k128_swiz":
            t = Tile(rows: 64, columns: 64, depth: 128, rowGroups: 2, columnGroups: 2, padding: 0, singleBuffered: true)
        case "k128_n32_4x1_p8":
            t = k128N32P8Tile
        case "k128_n32_4x1":
            t = Tile(rows: 64, columns: 32, depth: 128, rowGroups: 4, columnGroups: 1, padding: 0, singleBuffered: true)
        default:
            let v = s.split(separator: ",").compactMap { Int($0) }
            guard v.count == 6 || v.count == 7 else { return nil }
            t = Tile(
                rows: v[0], columns: v[1], depth: v[2], rowGroups: v[3], columnGroups: v[4],
                padding: v[5], singleBuffered: v.count == 7 && v[6] != 0)
        }
        guard let tile = t, tile.valid else { return nil }
        return tile
    }

    static let envModeTile: Tile? = parseModeTile(
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_PREFILL_MODE"])
    static let envDownModeTile: Tile? = parseModeTile(
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_PREFILL_DOWN_MODE"])

    /// Selects the tile for a prefill call: honors `tileOverride`, `DARKBLOOM_INKLING2_MOE_PREFILL_TILE`,
    /// `DARKBLOOM_INKLING2_MOE_PREFILL_MODE`, else defaults to `k128N32P8Tile` (with `c1k128P8Tile` for down).
    static func tileFor(rows: Int, topK: Int, experts: Int) -> Tile {
        if let explicit = tileOverride ?? envTile ?? envModeTile { return explicit }
        return useC1k64P8 ? k128N32P8Tile : adaptiveTile
    }

    /// One expert bank as the kernels read it.
    struct Bank {
        let format: Inkling2ExpertFormat
        let weight: MLXArray
        let scales: MLXArray?
        let globalScale: MLXArray?
        let experts: Int
        let outputs: Int
        let inputs: Int

        init?(_ bank: Inkling2ExpertBank) {
            if let q = bank as? Inkling2QuantizedExpertBank {
                format = q.format
                weight = q.weight
                scales = q.scales
                globalScale = q.globalScale
            } else if let d = bank as? Inkling2DenseExpertBank {
                format = .dense
                weight = d.weight
                scales = nil
                globalScale = nil
            } else {
                return nil
            }
            experts = bank.experts
            outputs = bank.outputDimensions
            inputs = bank.inputDimensions
        }

        var formatCode: Int {
            switch format {
            case .dense: 0
            case .nvfp4: 1
            case .mxfp8: 2
            }
        }

        func stored(dtype: DType) -> Bool {
            guard weight.ndim == 3, weight.dim(0) == experts, weight.dim(1) == outputs else {
                return false
            }
            switch format {
            case .dense:
                return weight.dtype == dtype && weight.dim(2) == inputs
            case .nvfp4:
                return weight.dtype == .uint32 && weight.dim(2) * 8 == inputs
                    && scales?.dtype == .uint8 && scales?.shape == [experts, outputs, inputs / 16]
                    && globalScale?.dtype == .float32 && globalScale?.size == experts
            case .mxfp8:
                return weight.dtype == .uint32 && weight.dim(2) * 4 == inputs
                    && scales?.dtype == .uint8 && scales?.shape == [experts, outputs, inputs / 32]
            }
        }
    }

    /// Resolves a valid, zero-spill tile depth for a specific projection bank (e.g. stepping
    /// `BK = 128` down to `BK = 64` when `K % 128 != 0` or on `MXFP8` with `TM >= 2`).
    static func resolvedBankTile(_ tile: Tile, for bank: Bank) -> Tile? {
        var t = tile
        if bank.inputs % t.depth != 0 {
            guard bank.inputs % 64 == 0 else { return nil }
            t.depth = 64
        }
        let tm = t.rows / (16 * t.rowGroups)
        if bank.format == .mxfp8 && t.depth >= 128 && tm >= 2 && bank.inputs % 64 == 0 {
            t.depth = 64
        }
        return t.valid ? t : nil
    }

    /// Whether the kernels take `rows` tokens of width `hidden` in `dtype`.
    static func covers(
        rows: Int, hidden: Int, dtype: DType, topK: Int, gateUp: Bank, down: Bank, tile: Tile
    ) -> Bool {
        let intermediate = gateUp.outputs / 2
        return active && tile.valid && dtype == .bfloat16 && rows > 0 && topK > 0
            && topK <= gateUp.experts && gateUp.experts <= 1024
            && rows * topK <= Int(Int32.max) / max(gateUp.outputs, hidden)
            && gateUp.format == down.format && gateUp.experts == down.experts
            && gateUp.inputs == hidden && down.outputs == hidden && down.inputs == intermediate
            && gateUp.outputs % 2 == 0 && gateUp.outputs % tile.columns == 0
            && hidden % tile.columns == 0 && hidden % 8 == 0
            && resolvedBankTile(tile, for: gateUp) != nil
            && resolvedBankTile(tile, for: down) != nil
            && gateUp.stored(dtype: dtype) && down.stored(dtype: dtype)
    }

    static func selectTile(
        rows: Int, hidden: Int, dtype: DType, topK: Int, gateUp: Bank, down: Bank
    ) -> Tile? {
        let preferred = tileFor(rows: rows, topK: topK, experts: gateUp.experts)
        if covers(rows: rows, hidden: hidden, dtype: dtype, topK: topK, gateUp: gateUp, down: down, tile: preferred) {
            return preferred
        }
        if tileOverride == nil, envTile == nil, preferred != defaultTile,
            covers(rows: rows, hidden: hidden, dtype: dtype, topK: topK, gateUp: gateUp, down: down, tile: defaultTile)
        {
            return defaultTile
        }
        return nil
    }

    /// `Inkling2SparseMoE` for a prefill call: the module's router, then the
    /// grouped kernels. Nil when the kernels are off or do not cover the call.
    static func sparseMoE(_ moe: Inkling2SparseMoE, _ x: MLXArray) -> MLXArray? {
        guard active, let gateUp = Bank(moe.experts.gateUp), let down = Bank(moe.experts.down)
        else { return nil }
        let shape = x.shape
        let flat = x.reshaped(-1, shape.last!)
        guard let tile = selectTile(
            rows: flat.dim(0), hidden: flat.dim(1), dtype: x.dtype, topK: moe.router.topK,
            gateUp: gateUp, down: down)
        else { return nil }
        let presorted: Bool
        let indices: MLXArray
        let weights: MLXArray
        let routerHist: (blkCnt: MLXArray, locRank: MLXArray)? = nil
        if let routed = Inkling2ExactFP32.routePrefill(
            moe.router, flat, sortAscending: Inkling2Diagnostics.routerIndices == nil)
        {
            (indices, weights) = routed
            presorted = Inkling2Diagnostics.routerIndices == nil
        } else {
            (indices, weights) = moe.router(flat)
            presorted = false
        }
        Inkling2Diagnostics.section?("router", [indices, weights])
        return experts(
            flat, indices: indices, weights: weights, gateUp: gateUp, down: down,
            gateCap: moe.gateSoftcap, upCap: moe.upSoftcap, tile: tile, presorted: presorted,
            routerHist: routerHist
        ).reshaped(shape)
    }

    /// Fused prefill `Inkling2SparseMoE` + `postMLPConvolution` + FP32 residual + next conv state.
    /// `residualParts`: BF16 `conv` and `hidden` with `residual == float(hidden) + float(conv)` (`float(conv)`
    /// without `hidden`), read by the uint4 combine instead of `residual`.
    static func sparseMoEWithPostMLP(
        _ moe: Inkling2SparseMoE, _ x: MLXArray, _ conv: Inkling2ShortConvolution,
        residual: MLXArray, residualParts: (conv: MLXArray, hidden: MLXArray?)? = nil,
        dtype: DType, slot: Int, state: Inkling2StepState
    ) -> (output: MLXArray, next: MLXArray)? {
        guard active, postMLPFuseEnabled, Inkling2StageFusion.active, Inkling2Diagnostics.section == nil,
            x.ndim == 3, x.dtype == .bfloat16, residual.shape == x.shape, residual.dtype == .float32,
            dtype == .bfloat16, let gateUp = Bank(moe.experts.gateUp), let down = Bank(moe.experts.down)
        else { return nil }
        let (b, l, hidden) = (x.dim(0), x.dim(1), x.dim(2))
        let (kConv, topK, bt, tg) = (conv.kernel, moe.router.topK, combineTile, combineThreads)
        guard b > 0, l > 0, kConv >= 2, kConv <= 8, topK <= 255, conv.weight.size == hidden * kConv,
            hidden % 4 == 0, (bt + kConv - 1) * topK * 8 <= 16_384,
            !((state as? Inkling2EngineStepState)?.capturesPositions ?? false)
        else { return nil }
        let flat = x.reshaped(b * l, hidden)
        guard let tile = selectTile(
            rows: b * l, hidden: hidden, dtype: x.dtype, topK: topK, gateUp: gateUp, down: down)
        else { return nil }
        let stored = state.convState(slot: slot, .postMLP)
        let hasPrev = stored != nil
        if let stored {
            guard stored.shape == [b, kConv - 1, hidden], stored.dtype == x.dtype else { return nil }
        }
        let prev = stored ?? constants.dummy(x.dtype)
        guard [.bfloat16, .float16, .float32].contains(conv.weight.dtype) else { return nil }
        let presorted: Bool
        let indices: MLXArray
        let weights: MLXArray
        let routerHist: (blkCnt: MLXArray, locRank: MLXArray)? = nil
        if let routed = Inkling2ExactFP32.routePrefill(
            moe.router, flat, sortAscending: Inkling2Diagnostics.routerIndices == nil)
        {
            (indices, weights) = routed
            presorted = Inkling2Diagnostics.routerIndices == nil
        } else {
            (indices, weights) = moe.router(flat)
            presorted = false
        }
        Inkling2Diagnostics.section?("router", [indices, weights])
        let pairs = b * l * topK
        let flatIndices = (indices.dtype == .uint32 ? indices : indices.asType(.uint32)).reshaped(pairs)
        let (projected, invOrder) = expertsProjected(
            flat, flatIndices: flatIndices, topK: topK, gateUp: gateUp, down: down,
            gateCap: moe.gateSoftcap, upCap: moe.upSoftcap, tile: tile, routerHist: routerHist)
        let w = (weights.dtype == .float32 ? weights : weights.asType(.float32)).reshaped(pairs)
        let chunks = (l + bt - 1) / bt
        let twCode = conv.weight.dtype == .float32 ? 2 : (conv.weight.dtype == .float16 ? 1 : 0)
        let engine = state as? Inkling2EngineStepState
        let attentionNext: MLXArray? = {
            guard packedSSMEnabled, let engine, engine.dtype == dtype, l > 16,
                let next = engine.prefillAttentionStateForPackedSSM(slot: slot),
                next.shape == [b, kConv - 1, hidden], next.dtype == x.dtype
            else { return nil }
            return next
        }()
        let packedSSM = attentionNext != nil
        let useCombineU4 = (Inkling2PrefillOpt.regNaxOpt & 2) != 0
            && x.dtype == .bfloat16 && dtype == .bfloat16 && hidden % 8 == 0 && topK <= 16
        let parts = residualParts.flatMap { p -> (conv: MLXArray, hidden: MLXArray?)? in
            guard useCombineU4, p.conv.shape == x.shape, p.conv.dtype == x.dtype,
                p.hidden.map({ $0.shape == x.shape && $0.dtype == x.dtype }) ?? true
            else { return nil }
            return p
        }
        func combineLaunch(prefetch: Bool, u4: Bool, res16: Bool = false, addHid: Bool = false)
            -> MLXFast.MLXFastKernel.Launch
        {
            let key = Key(
                kind: (packedSSM ? 6 : 4) + (u4 ? 200 : (prefetch ? 100 : 0)),
                format: (kConv << 5) | (twCode << 2) | (presorted ? 2 : 0) | (hasPrev ? 1 : 0)
                    | (res16 ? 1 << 10 : 0) | (addHid ? 1 << 11 : 0),
                n: hidden, k: b, experts: l, topK: topK, rows: b * l, tile: Tile())
            return launches.launch(key) {
                let tgEff = u4
                    ? (ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_MOE_COMBINE_TG"] != nil ? tg : 32)
                    : tg
                let kernel: MLXFast.MLXFastKernel
                if u4 && res16 {
                    kernel = packedSSM ? combinePackedPostMLPU4Res16Kernel : combinePostMLPU4Res16Kernel
                } else if u4 {
                    kernel = packedSSM ? combinePackedPostMLPU4Kernel : combinePostMLPU4Kernel
                } else {
                    kernel = packedSSM
                        ? (prefetch ? combinePackedPostMLPPrefetchKernel : combinePackedPostMLPKernel)
                        : (prefetch ? combinePostMLPPrefetchKernel : combinePostMLPKernel)
                }
                let cols = u4 ? (hidden / 8) : (hidden / 4)
                var template: [(String, any KernelTemplateArg)] = [
                    ("T", x.dtype), ("TW", conv.weight.dtype), ("N", hidden), ("TOPK", topK),
                    ("KCONV", kConv), ("BT", bt), ("HAS_PREV", hasPrev), ("SORTED_ASC", presorted),
                    ("DIV", Inkling2StageFusion.bits(sqrt(Float(kConv + 1)))),
                ]
                if res16 { template.append(("ADD_HID", addHid)) }
                return kernel.prepare(
                    template: template,
                    grid: ((cols + tgEff - 1) / tgEff * tgEff, chunks * b, 1), threadGroup: (tgEff, 1, 1),
                    outputShapes: [[b, l, hidden], [b, kConv - 1, packedSSM ? 2 * hidden : hidden]],
                    outputDTypes: [dtype, x.dtype])
            }
        }
        let prefetch = combinePrefetchEnabled && topK <= 16
        let launch = combineLaunch(
            prefetch: prefetch, u4: useCombineU4, res16: parts != nil, addHid: parts?.hidden != nil)
        let common = [projected, flatIndices, invOrder, w, prev, conv.weight]
        func withNext(_ inputs: [MLXArray]) -> [MLXArray] { attentionNext.map { inputs + [$0] } ?? inputs }
        let inputs = withNext(
            parts.map { common + [$0.conv.reshaped(b, l, hidden), $0.hidden?.reshaped(b, l, hidden) ?? constants.dummy(x.dtype)] }
                ?? common + [residual.reshaped(b, l, hidden)])
        let out = launch(inputs)
        if (prefetch || useCombineU4) && combinePrefetchCheck {
            checkCombinePrefetch(
                variant: (packedSSM ? 2 : 0) | (hasPrev ? 1 : 0) | (useCombineU4 ? 4 : 0)
                    | (parts != nil ? 8 : 0) | (parts?.hidden != nil ? 16 : 0),
                out, combineLaunch(prefetch: false, u4: false)(withNext(common + [residual.reshaped(b, l, hidden)])))
        }
        if attentionNext != nil, let engine {
            engine.stagePrefillPackedSSM(slot: slot, ssm: out[1], length: l)
            return (out[0], out[1][0..., 0..., hidden...])
        }
        state.setConvState(slot: slot, .postMLP, out[1], input: out[0])
        return (out[0], out[1])
    }

    /// Runs plan + gate/up + down prefill GEMMs returning `projected` `[R * topK, H]` in sorted
    /// expert order plus `invOrder` mapping token-pair index `i` -> sorted row `slot`.
    static func expertsProjected(
        _ x: MLXArray, flatIndices: MLXArray, topK: Int, gateUp: Bank, down: Bank,
        gateCap: Float, upCap: Float, tile: Tile,
        routerHist: (blkCnt: MLXArray, locRank: MLXArray)? = nil
    ) -> (projected: MLXArray, invOrder: MLXArray) {
        let rows = x.dim(0)
        let pairs = rows * topK
        let experts = gateUp.experts
        if regNaxActive, x.dtype == .bfloat16,
            gateUp.outputs % 64 == 0, down.outputs % 64 == 0,
            let upPack = regNaxLookup(gateUp.weight), upPack.isW13,
            let dnPack = regNaxLookup(down.weight), !dnPack.isW13
        {
            return expertsProjectedRegNax(
                x, flatIndices: flatIndices, topK: topK, gateUp: gateUp, down: down,
                upPack: upPack, dnPack: dnPack, gateCap: gateCap, upCap: upCap,
                routerHist: routerHist)
        }
        let maximumTiles = pairs / tile.rows + min(experts, pairs)
        let downTile: Tile = {
            let explicitDown = envDownTile ?? envDownModeTile
            let defaultDown: Tile? = (tileOverride == nil && envTile == nil && envModeTile == nil
                && useC1k64P8 && tile == k128N32P8Tile) ? c1k128P8Tile : nil
            if let dt = explicitDown ?? defaultDown, tileOverride == nil, dt.rows == tile.rows,
                covers(rows: rows, hidden: x.dim(1), dtype: x.dtype, topK: topK, gateUp: gateUp, down: down, tile: dt)
            {
                return dt
            }
            return tile
        }()

        let plan = runPlan(
            flatIndices: flatIndices, rows: rows, pairs: pairs, experts: experts, topK: topK,
            bm: tile.rows, adaptMode: 0, maximumTiles: maximumTiles, routerHist: routerHist)
        Inkling2Diagnostics.section?("moe-sort", plan)

        func product(_ input: MLXArray, _ bank: Bank, up: Bool, useTile: Tile) -> MLXArray {
            let effTile = resolvedBankTile(useTile, for: bank) ?? useTile
            let (n, k) = (bank.outputs, bank.inputs)
            let table = up && input.dtype == .bfloat16 && useActivationFactors && pairs >= 1024
                && gateCap.isFinite && gateCap > 0 && upCap.isFinite && upCap > 0
            let useWide32 = wide32Active && bank.format == .nvfp4 && effTile.depth % 32 == 0
            let useVF1KK16 = vf1KK16Active
            let deqFastFlag = input.dtype == .bfloat16 && deqFast
            let earlyDeqFlag = earlyDeqMode >= (up ? 1 : 2)
            let baseKind = table ? 5 : (up ? 1 : 2)
            let flags = (useWide32 ? 1 : 0) | (useVF1KK16 ? 2 : 0)
            let key = Key(
                kind: baseKind + flags * 8, format: bank.formatCode, n: n, k: k, experts: experts,
                topK: topK, rows: rows, tile: effTile)
            let launch = launches.launch(key) {
                gemmKernel.prepare(
                    template: [
                        ("T", input.dtype), ("FMT", bank.formatCode), ("N", n), ("K", k),
                        ("E", experts), ("TOPK", topK), ("BM", effTile.rows), ("BN", effTile.columns),
                        ("BK", effTile.depth), ("WM", effTile.rowGroups), ("WN", effTile.columnGroups),
                        ("PAD", effTile.padding), ("SB", effTile.singleBuffered), ("WIDE32", useWide32),
                        ("VF1_KK16", useVF1KK16), ("RELAX", true), ("UP", up), ("TABLE", table),
                        ("DEQ_FAST", deqFastFlag),
                        ("EARLY_DEQ", earlyDeqFlag),
                    ],
                    grid: (n / effTile.columns * effTile.threads, maximumTiles, 1),
                    threadGroup: (effTile.threads, 1, 1),
                    outputShapes: [[pairs, up ? n / 2 : n]], outputDTypes: [input.dtype])
            }
            return launch([
                input, plan[0], plan[1], bank.weight, bank.scales ?? constants.bytes,
                bank.globalScale ?? constants.ones,
                table ? constants.activationFactors(gateCap, upCap) : constants.caps(gateCap, upCap),
            ])[0]
        }

        let activated = product(x, gateUp, up: true, useTile: tile)
        Inkling2Diagnostics.section?("moe-gate-up+act", [activated])
        let projected = product(activated, down, up: false, useTile: downTile)
        Inkling2Diagnostics.section?("moe-down", [projected])
        return (projected, plan[2])
    }

    /// The routed experts of `x` `[R, H]` for `indices` `[R, topK]` (distinct
    /// per row) and FP32 route `weights` `[R, topK]`; `[R, H]` in `x.dtype`.
    /// The caller checks `covers`.
    static func experts(
        _ x: MLXArray, indices: MLXArray, weights: MLXArray, gateUp: Bank, down: Bank,
        gateCap: Float, upCap: Float, tile: Tile, presorted: Bool = false,
        routerHist: (blkCnt: MLXArray, locRank: MLXArray)? = nil
    ) -> MLXArray {
        let (rows, hidden, topK) = (x.dim(0), x.dim(1), indices.dim(1))
        let pairs = rows * topK
        let flatIndices = (indices.dtype == .uint32 ? indices : indices.asType(.uint32))
            .reshaped(pairs)
        let (projected, invOrder) = expertsProjected(
            x, flatIndices: flatIndices, topK: topK, gateUp: gateUp, down: down,
            gateCap: gateCap, upCap: upCap, tile: tile, routerHist: routerHist)

        let tg = min(512, max(32, ((hidden / 8 + 31) / 32) * 32))
        let combine = launches.launch(
            Key(
                kind: 3, format: presorted ? 1 : 0, n: hidden, k: 0, experts: 0, topK: topK,
                rows: rows, tile: tile)
        ) {
            combineKernel.prepare(
                template: [
                    ("T", x.dtype), ("N", hidden), ("TOPK", topK), ("SORTED_ASC", presorted),
                ],
                grid: (tg, rows, 1), threadGroup: (tg, 1, 1),
                outputShapes: [[rows, hidden]], outputDTypes: [x.dtype])
        }
        let w = (weights.dtype == .float32 ? weights : weights.asType(.float32)).reshaped(pairs)
        return combine([projected, flatIndices, invOrder, w])[0]
    }

    // MARK: - Launches

    struct Key: Hashable {
        let kind: Int
        let format: Int
        let n: Int
        let k: Int
        let experts: Int
        let topK: Int
        let rows: Int
        let tile: Tile
    }

    final class Launches: @unchecked Sendable {
        private let lock = NSLock()
        private var launches: [Key: MLXFast.MLXFastKernel.Launch] = [:]
        /// Row counts vary with chunking; start over rather than keep every one.
        static let capacity = 1024

        func launch(_ key: Key, _ make: () -> MLXFast.MLXFastKernel.Launch)
            -> MLXFast.MLXFastKernel.Launch
        {
            lock.withLock {
                if let l = launches[key] { return l }
                if launches.count >= Self.capacity { launches.removeAll() }
                let l = make()
                launches[key] = l
                return l
            }
        }
    }

    static let launches = Launches()

    final class Constants: @unchecked Sendable {
        private let lock = NSLock()
        private var caps: [UInt64: MLXArray] = [:]
        private var activationTables: [UInt64: MLXArray] = [:]
        // Eight elements: smaller inputs bind in the constant address space.
        let bytes = MLXArray([UInt8](repeating: 0, count: 8))
        let ones = MLXArray([Float](repeating: 1, count: 8))
        let bf16Zeros = MLXArray.zeros([8], dtype: .bfloat16)
        let bf16Zeros64 = MLXArray.zeros([64], dtype: .bfloat16)
        let f16Zeros = MLXArray.zeros([8], dtype: .float16)
        let f32Zeros = MLXArray.zeros([8], dtype: .float32)
        let u32Zeros = MLXArray.zeros([8], dtype: .uint32)

        func dummy(_ dtype: DType) -> MLXArray {
            switch dtype {
            case .bfloat16: bf16Zeros
            case .float16: f16Zeros
            default: f32Zeros
            }
        }

        func caps(_ gate: Float, _ up: Float) -> MLXArray {
            lock.withLock {
                let key = UInt64(gate.bitPattern) << 32 | UInt64(up.bitPattern)
                if let a = caps[key] { return a }
                let a = MLXArray([gate, up])
                eval(a)
                caps[key] = a
                return a
            }
        }

        func activationFactors(_ gate: Float, _ up: Float) -> MLXArray {
            let params = caps(gate, up)
            let key = UInt64(gate.bitPattern) << 32 | UInt64(up.bitPattern)
            return lock.withLock {
                if let values = activationTables[key] { return values }
                let values = activationTableKernel(
                    [params], grid: (131_072, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[131_072]], outputDTypes: [.float32])[0]
                eval(values)
                if activationTables.count >= 16 { activationTables.removeAll() }
                activationTables[key] = values
                return values
            }
        }
    }

    static let constants = Constants()

    // MARK: - Kernels

    static let activationHeader = #"""
namespace inkling_prefill_act {
inline float gate(float z, float cap) {
    return (metal::precise::tanh(z / cap) * cap) * (1.0f / (1.0f + metal::precise::exp(-z)));
}
inline float up(float z, float cap) {
    return metal::precise::tanh(z / cap) * cap;
}
}
"""#

    /// The GEMM rounds gate and up to BF16 before activation; cache the two
    /// separate Float32 factors, keeping the final product and BF16 cast intact.
    static let activationTableKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_act_factors", inputNames: ["caps"], outputNames: ["out"],
        source: #"""
const uint i = thread_position_in_grid.x;
const float z = as_type<float>((i & 65535u) << 16);
out[i] = i < 65536u ? inkling_prefill_act::gate(z, caps[0]) : inkling_prefill_act::up(z, caps[1]);
"""#,
        header: activationHeader)

    /// One threadgroup of 1024 threads groups the pairs by expert: `order`
    /// lists the pairs by ascending expert and `tiles` has one
    /// (expert, first, count, 0) row per tile of at most BM pairs in ascending
    /// expert order (keeping split hot-expert chunks adjacent in SLC and streaming
    /// expert weights linearly from DRAM), expert -1 past the last.
    static let planKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_plan", inputNames: ["idx"],
        outputNames: ["tiles", "order", "inv"],
        source: #"""
threadgroup atomic_int counts[E];
threadgroup int ntiles;
constexpr int EPL = (E + 31) / 32;
const int tid = int(thread_index_in_threadgroup);
const int nt = int(threads_per_threadgroup.x);
const int P = int(idx_shape[0]);
for (int e = tid; e < E; e += nt) atomic_store_explicit(&counts[e], 0, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int i = tid; i < P; i += nt) atomic_fetch_add_explicit(&counts[idx[i]], 1, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simdgroup_index_in_threadgroup == 0) {
    const int lane = int(thread_index_in_simdgroup);
    int tot[EPL];
    int pairs = 0, h_cnt = 0, b_cnt = 0, m_cnt = 0, s_cnt = 0;
    for (int j = 0; j < EPL; j++) {
        const int x = lane * EPL + j;
        const int c = x < E ? atomic_load_explicit(&counts[x], memory_order_relaxed) : 0;
        tot[j] = c;
        pairs += c;
        if constexpr (ADAPT == 1) {
            for (int q = 0; q * BM < c; q++) {
                const int rem = min(BM, c - q * BM);
                if (rem > 32) b_cnt += 2;
                else if (rem > 16) m_cnt += 1;
                else s_cnt += 1;
            }
        } else if constexpr (ADAPT >= 2) {
            if (c > 0) {
                const int tc = (c + 31) / 32;
                if (c > 64) h_cnt += tc;
                else if (c > 32) b_cnt += tc;
                else if (c > 16) m_cnt += tc;
                else s_cnt += tc;
            }
        } else {
            b_cnt += (c + BM - 1) / BM;
        }
    }
    int at = simd_prefix_exclusive_sum(pairs);
    if constexpr (ADAPT == 1) {
        int ob = simd_prefix_exclusive_sum(b_cnt);
        const int tot_b = simd_sum(b_cnt);
        const int tot_m = simd_sum(m_cnt);
        int om = tot_b + simd_prefix_exclusive_sum(m_cnt);
        int os = tot_b + tot_m + simd_prefix_exclusive_sum(s_cnt);
        for (int j = 0; j < EPL; j++) {
            const int x = lane * EPL + j;
            if (x < E) {
                atomic_store_explicit(&counts[x], at, memory_order_relaxed);
                for (int q = 0; q * BM < tot[j]; q++) {
                    const int rem = min(BM, tot[j] - q * BM);
                    const int fst = at + q * BM;
                    if (rem > 32) {
                        *reinterpret_cast<device int4*>(tiles + ob * 4) = int4(x, fst, rem, 1);
                        *reinterpret_cast<device int4*>(tiles + (ob + 1) * 4) = int4(x, fst, rem, 2);
                        ob += 2;
                    } else if (rem > 16) {
                        *reinterpret_cast<device int4*>(tiles + om * 4) = int4(x, fst, rem, 0);
                        om += 1;
                    } else {
                        *reinterpret_cast<device int4*>(tiles + os * 4) = int4(x, fst, rem, 0);
                        os += 1;
                    }
                }
                at += tot[j];
            }
        }
        if (lane == 31) ntiles = os;
    } else if constexpr (ADAPT >= 2) {
        int oh = simd_prefix_exclusive_sum(h_cnt);
        const int tot_h = simd_sum(h_cnt);
        int ob = tot_h + simd_prefix_exclusive_sum(b_cnt);
        const int tot_b = simd_sum(b_cnt);
        int om = tot_h + tot_b + simd_prefix_exclusive_sum(m_cnt);
        const int tot_m = simd_sum(m_cnt);
        int os = tot_h + tot_b + tot_m + simd_prefix_exclusive_sum(s_cnt);
        for (int j = 0; j < EPL; j++) {
            const int x = lane * EPL + j;
            if (x < E) {
                atomic_store_explicit(&counts[x], at, memory_order_relaxed);
                const int c = tot[j];
                if (c > 0) {
                    int dst = (c > 64) ? oh : (c > 32 ? ob : (c > 16 ? om : os));
                    for (int q = 0; q * 64 < c; q++) {
                        const int rem = min(64, c - q * 64);
                        const int fst = at + q * 64;
                        if constexpr (ADAPT == 3) {
                            if (rem > 48) {
                                *reinterpret_cast<device int4*>(tiles + dst * 4) = int4(x, fst, rem, 1);
                                *reinterpret_cast<device int4*>(tiles + (dst + 1) * 4) = int4(x, fst, rem, 2);
                                dst += 2;
                            } else if (rem > 32) {
                                *reinterpret_cast<device int4*>(tiles + dst * 4) = int4(x, fst, 32, 0);
                                *reinterpret_cast<device int4*>(tiles + (dst + 1) * 4) = int4(x, fst + 32, rem - 32, 0);
                                dst += 2;
                            } else {
                                *reinterpret_cast<device int4*>(tiles + dst * 4) = int4(x, fst, rem, 0);
                                dst += 1;
                            }
                        } else {
                            if (rem > 32) {
                                *reinterpret_cast<device int4*>(tiles + dst * 4) = int4(x, fst, rem, 1);
                                *reinterpret_cast<device int4*>(tiles + (dst + 1) * 4) = int4(x, fst, rem, 2);
                                dst += 2;
                            } else {
                                *reinterpret_cast<device int4*>(tiles + dst * 4) = int4(x, fst, rem, 0);
                                dst += 1;
                            }
                        }
                    }
                    if (c > 64) oh = dst;
                    else if (c > 32) ob = dst;
                    else if (c > 16) om = dst;
                    else os = dst;
                }
                at += c;
            }
        }
        if (lane == 31) ntiles = os;
    } else {
        int ob = simd_prefix_exclusive_sum(b_cnt);
        for (int j = 0; j < EPL; j++) {
            const int x = lane * EPL + j;
            if (x < E) {
                atomic_store_explicit(&counts[x], at, memory_order_relaxed);
                for (int q = 0; q * BM < tot[j]; q++) {
                    *reinterpret_cast<device int4*>(tiles + ob * 4) =
                        int4(x, at + q * BM, min(BM, tot[j] - q * BM), 0);
                    ob += 1;
                }
                at += tot[j];
            }
        }
        if (lane == 31) ntiles = ob;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
// Order inside an expert is not fixed: every pair's result depends only on its own row.
for (int i = tid; i < P; i += nt) {
    const uint e = idx[i];
    const int slot = atomic_fetch_add_explicit(&counts[e], 1, memory_order_relaxed);
    order[slot] = i;
    inv[i] = slot;
}
const int maxt = (ADAPT > 0) ? (P / 32 + min(E, P)) : (P / BM + min(E, P));
for (int row = ntiles + tid; row < maxt; row += nt) {
    *reinterpret_cast<device int4*>(tiles + row * 4) = int4(-1, 0, 0, 0);
}
"""#)

    /// Single-TG 512t (16-SG) privatized planner (`DARKBLOOM_INKLING2_MOE_PLAN_PAR=1`):
    /// 16x lower TG atomic contention, single register-cached `uint4` read of `idx`,
    /// zero Phase-3 atomics, and coalesced `int4` `inv` stores (`49 GPR, 0 B spill`).
    private static let planFastKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_plan_fast", inputNames: ["idx"],
        outputNames: ["tiles", "order", "inv"],
        source: #"""
constexpr int NT = NSG * 32;
constexpr int EPL = (E + 31) / 32;
threadgroup atomic_uint sg_cnt[NSG][E];
threadgroup ushort sg_base[NSG][E];
threadgroup int tot_cnt[E];
threadgroup int exp_base[E];
threadgroup int ntiles;
const int tid = int(thread_index_in_threadgroup);
const int sg = int(simdgroup_index_in_threadgroup);
const int lane = int(thread_index_in_simdgroup);
const int P = int(idx_shape[0]);
const int P4 = P >> 2;
for (int i = tid; i < NSG * E; i += NT)
    atomic_store_explicit(&sg_cnt[i / E][i % E], 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);

const device uint4* idx4 = reinterpret_cast<const device uint4*>(idx);
uint4 ev[MAX_U4];
uint4 rv[MAX_U4];
#pragma clang loop unroll(full)
for (int it = 0; it < MAX_U4; ++it) {
    const int p4 = it * NT + tid;
    if (p4 < P4) {
        const uint4 e = idx4[p4];
        ev[it] = e;
        rv[it] = uint4(
            atomic_fetch_add_explicit(&sg_cnt[sg][e.x], 1u, memory_order_relaxed),
            atomic_fetch_add_explicit(&sg_cnt[sg][e.y], 1u, memory_order_relaxed),
            atomic_fetch_add_explicit(&sg_cnt[sg][e.z], 1u, memory_order_relaxed),
            atomic_fetch_add_explicit(&sg_cnt[sg][e.w], 1u, memory_order_relaxed)
        );
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid < E) {
    int acc = 0;
    #pragma clang loop unroll(full)
    for (int s = 0; s < NSG; ++s) {
        sg_base[s][tid] = ushort(acc);
        acc += int(atomic_load_explicit(&sg_cnt[s][tid], memory_order_relaxed));
    }
    tot_cnt[tid] = acc;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0) {
    int tot[EPL];
    int pairs = 0, h_cnt = 0, b_cnt = 0, m_cnt = 0, s_cnt = 0;
    #pragma clang loop unroll(full)
    for (int j = 0; j < EPL; ++j) {
        const int x = lane * EPL + j;
        const int c = x < E ? tot_cnt[x] : 0;
        tot[j] = c;
        pairs += c;
        if constexpr (ADAPT == 1) {
            for (int q = 0; q * BM < c; q++) {
                const int rem = min(BM, c - q * BM);
                if (rem > 32) b_cnt += 2;
                else if (rem > 16) m_cnt += 1;
                else s_cnt += 1;
            }
        } else if constexpr (ADAPT >= 2) {
            if (c > 0) {
                const int tc = (c + 31) / 32;
                if (c > 64) h_cnt += tc;
                else if (c > 32) b_cnt += tc;
                else if (c > 16) m_cnt += tc;
                else s_cnt += tc;
            }
        } else {
            b_cnt += (c + BM - 1) / BM;
        }
    }
    int at = simd_prefix_exclusive_sum(pairs);
    if constexpr (ADAPT == 1) {
        int ob = simd_prefix_exclusive_sum(b_cnt);
        const int tot_b = simd_sum(b_cnt);
        const int tot_m = simd_sum(m_cnt);
        int om = tot_b + simd_prefix_exclusive_sum(m_cnt);
        int os = tot_b + tot_m + simd_prefix_exclusive_sum(s_cnt);
        for (int j = 0; j < EPL; ++j) {
            const int x = lane * EPL + j;
            if (x < E) {
                exp_base[x] = at;
                for (int q = 0; q * BM < tot[j]; ++q) {
                    const int rem = min(BM, tot[j] - q * BM);
                    const int fst = at + q * BM;
                    if (rem > 32) {
                        *reinterpret_cast<device int4*>(tiles + ob * 4) = int4(x, fst, rem, 1);
                        *reinterpret_cast<device int4*>(tiles + (ob + 1) * 4) = int4(x, fst, rem, 2);
                        ob += 2;
                    } else if (rem > 16) {
                        *reinterpret_cast<device int4*>(tiles + om * 4) = int4(x, fst, rem, 0);
                        om += 1;
                    } else {
                        *reinterpret_cast<device int4*>(tiles + os * 4) = int4(x, fst, rem, 0);
                        os += 1;
                    }
                }
                at += tot[j];
            }
        }
        if (lane == 31) ntiles = os;
    } else if constexpr (ADAPT >= 2) {
        int oh = simd_prefix_exclusive_sum(h_cnt);
        const int tot_h = simd_sum(h_cnt);
        int ob = tot_h + simd_prefix_exclusive_sum(b_cnt);
        const int tot_b = simd_sum(b_cnt);
        int om = tot_h + tot_b + simd_prefix_exclusive_sum(m_cnt);
        const int tot_m = simd_sum(m_cnt);
        int os = tot_h + tot_b + tot_m + simd_prefix_exclusive_sum(s_cnt);
        for (int j = 0; j < EPL; ++j) {
            const int x = lane * EPL + j;
            if (x < E) {
                exp_base[x] = at;
                const int c = tot[j];
                if (c > 0) {
                    int dst = (c > 64) ? oh : (c > 32 ? ob : (c > 16 ? om : os));
                    for (int q = 0; q * 64 < c; ++q) {
                        const int rem = min(64, c - q * 64);
                        const int fst = at + q * 64;
                        if constexpr (ADAPT == 3) {
                            if (rem > 48) {
                                *reinterpret_cast<device int4*>(tiles + dst * 4) = int4(x, fst, rem, 1);
                                *reinterpret_cast<device int4*>(tiles + (dst + 1) * 4) = int4(x, fst, rem, 2);
                                dst += 2;
                            } else if (rem > 32) {
                                *reinterpret_cast<device int4*>(tiles + dst * 4) = int4(x, fst, 32, 0);
                                *reinterpret_cast<device int4*>(tiles + (dst + 1) * 4) = int4(x, fst + 32, rem - 32, 0);
                                dst += 2;
                            } else {
                                *reinterpret_cast<device int4*>(tiles + dst * 4) = int4(x, fst, rem, 0);
                                dst += 1;
                            }
                        } else {
                            if (rem > 32) {
                                *reinterpret_cast<device int4*>(tiles + dst * 4) = int4(x, fst, rem, 1);
                                *reinterpret_cast<device int4*>(tiles + (dst + 1) * 4) = int4(x, fst, rem, 2);
                                dst += 2;
                            } else {
                                *reinterpret_cast<device int4*>(tiles + dst * 4) = int4(x, fst, rem, 0);
                                dst += 1;
                            }
                        }
                    }
                    if (c > 64) oh = dst;
                    else if (c > 32) ob = dst;
                    else if (c > 16) om = dst;
                    else os = dst;
                }
                at += c;
            }
        }
        if (lane == 31) ntiles = os;
    } else {
        int ob = simd_prefix_exclusive_sum(b_cnt);
        for (int j = 0; j < EPL; ++j) {
            const int x = lane * EPL + j;
            if (x < E) {
                exp_base[x] = at;
                for (int q = 0; q * BM < tot[j]; ++q) {
                    *reinterpret_cast<device int4*>(tiles + ob * 4) =
                        int4(x, at + q * BM, min(BM, tot[j] - q * BM), 0);
                    ob += 1;
                }
                at += tot[j];
            }
        }
        if (lane == 31) ntiles = ob;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

device int4* inv4 = reinterpret_cast<device int4*>(inv);
#pragma clang loop unroll(full)
for (int it = 0; it < MAX_U4; ++it) {
    const int p4 = it * NT + tid;
    if (p4 < P4) {
        const uint4 e = ev[it], r = rv[it];
        const int s0 = exp_base[e.x] + int(sg_base[sg][e.x]) + int(r.x);
        const int s1 = exp_base[e.y] + int(sg_base[sg][e.y]) + int(r.y);
        const int s2 = exp_base[e.z] + int(sg_base[sg][e.z]) + int(r.z);
        const int s3 = exp_base[e.w] + int(sg_base[sg][e.w]) + int(r.w);
        const int base_i = p4 << 2;
        order[s0] = base_i + 0;
        order[s1] = base_i + 1;
        order[s2] = base_i + 2;
        order[s3] = base_i + 3;
        inv4[p4] = int4(s0, s1, s2, s3);
    }
}
const int maxt = (ADAPT > 0) ? (P / 32 + min(E, P)) : (P / BM + min(E, P));
for (int row = ntiles + tid; row < maxt; row += NT)
    *reinterpret_cast<device int4*>(tiles + row * 4) = int4(-1, 0, 0, 0);
"""#)

    /// Multi-TG zero-atomic parallel planner (`DARKBLOOM_INKLING2_MOE_PLAN_PAR=2`):
    /// consumes router-epilogue `blk_cnt[NB, E]` + `loc_rank[P]` across `NB = (M+15)/16`
    /// threadgroups (32 cores at M=512, 28 GPR, 0 B spill, 1028 B TG, zero atomics).
    private static let planParKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_plan_par", inputNames: ["idx", "blk_cnt", "loc_rank"],
        outputNames: ["tiles", "order", "inv"],
        source: #"""
constexpr int NT = E;
constexpr int EPL = (E + 31) / 32;
threadgroup int tot_cnt[E];
threadgroup int my_base[E];
threadgroup int ntiles;
const int b = int(threadgroup_position_in_grid.x);
const int NB = int(blk_cnt_shape[0]);
const int tid = int(thread_index_in_threadgroup);
const int sg = int(simdgroup_index_in_threadgroup);
const int lane = int(thread_index_in_simdgroup);
const int P = int(idx_shape[0]);

int pre = 0, tot_e = 0;
for (int k = 0; k < NB; ++k) {
    const int c = int(blk_cnt[k * E + tid]);
    if (k < b) pre += c;
    tot_e += c;
}
tot_cnt[tid] = tot_e;
my_base[tid] = pre;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0) {
    int tot[EPL];
    int pairs = 0, h_cnt = 0, b_cnt = 0, m_cnt = 0, s_cnt = 0;
    #pragma clang loop unroll(full)
    for (int j = 0; j < EPL; ++j) {
        const int x = lane * EPL + j;
        const int c = x < E ? tot_cnt[x] : 0;
        tot[j] = c;
        pairs += c;
        if (b == 0) {
            if constexpr (ADAPT == 1) {
                for (int q = 0; q * BM < c; ++q) {
                    const int rem = min(BM, c - q * BM);
                    if (rem > 32) b_cnt += 2;
                    else if (rem > 16) m_cnt += 1;
                    else s_cnt += 1;
                }
            } else if constexpr (ADAPT >= 2) {
                if (c > 0) {
                    const int tc = (c + 31) / 32;
                    if (c > 64) h_cnt += tc;
                    else if (c > 32) b_cnt += tc;
                    else if (c > 16) m_cnt += tc;
                    else s_cnt += tc;
                }
            } else {
                b_cnt += (c + BM - 1) / BM;
            }
        }
    }
    int at = simd_prefix_exclusive_sum(pairs);
    if (b == 0) {
        if constexpr (ADAPT == 1) {
            int ob = simd_prefix_exclusive_sum(b_cnt);
            const int tot_b = simd_sum(b_cnt);
            const int tot_m = simd_sum(m_cnt);
            int om = tot_b + simd_prefix_exclusive_sum(m_cnt);
            int os = tot_b + tot_m + simd_prefix_exclusive_sum(s_cnt);
            for (int j = 0; j < EPL; ++j) {
                const int x = lane * EPL + j;
                if (x < E) {
                    my_base[x] += at;
                    for (int q = 0; q * BM < tot[j]; ++q) {
                        const int rem = min(BM, tot[j] - q * BM);
                        const int fst = at + q * BM;
                        if (rem > 32) {
                            *reinterpret_cast<device int4*>(tiles + ob * 4) = int4(x, fst, rem, 1);
                            *reinterpret_cast<device int4*>(tiles + (ob + 1) * 4) = int4(x, fst, rem, 2);
                            ob += 2;
                        } else if (rem > 16) {
                            *reinterpret_cast<device int4*>(tiles + om * 4) = int4(x, fst, rem, 0);
                            om += 1;
                        } else {
                            *reinterpret_cast<device int4*>(tiles + os * 4) = int4(x, fst, rem, 0);
                            os += 1;
                        }
                    }
                    at += tot[j];
                }
            }
            if (lane == 31) ntiles = os;
        } else if constexpr (ADAPT >= 2) {
            int oh = simd_prefix_exclusive_sum(h_cnt);
            const int tot_h = simd_sum(h_cnt);
            int ob = tot_h + simd_prefix_exclusive_sum(b_cnt);
            const int tot_b = simd_sum(b_cnt);
            int om = tot_h + tot_b + simd_prefix_exclusive_sum(m_cnt);
            const int tot_m = simd_sum(m_cnt);
            int os = tot_h + tot_b + tot_m + simd_prefix_exclusive_sum(s_cnt);
            for (int j = 0; j < EPL; ++j) {
                const int x = lane * EPL + j;
                if (x < E) {
                    my_base[x] += at;
                    const int c = tot[j];
                    if (c > 0) {
                        int dst = (c > 64) ? oh : (c > 32 ? ob : (c > 16 ? om : os));
                        for (int q = 0; q * 64 < c; ++q) {
                            const int rem = min(64, c - q * 64);
                            const int fst = at + q * 64;
                            if constexpr (ADAPT == 3) {
                                if (rem > 48) {
                                    *reinterpret_cast<device int4*>(tiles + dst * 4) = int4(x, fst, rem, 1);
                                    *reinterpret_cast<device int4*>(tiles + (dst + 1) * 4) = int4(x, fst, rem, 2);
                                    dst += 2;
                                } else if (rem > 32) {
                                    *reinterpret_cast<device int4*>(tiles + dst * 4) = int4(x, fst, 32, 0);
                                    *reinterpret_cast<device int4*>(tiles + (dst + 1) * 4) = int4(x, fst + 32, rem - 32, 0);
                                    dst += 2;
                                } else {
                                    *reinterpret_cast<device int4*>(tiles + dst * 4) = int4(x, fst, rem, 0);
                                    dst += 1;
                                }
                            } else {
                                if (rem > 32) {
                                    *reinterpret_cast<device int4*>(tiles + dst * 4) = int4(x, fst, rem, 1);
                                    *reinterpret_cast<device int4*>(tiles + (dst + 1) * 4) = int4(x, fst, rem, 2);
                                    dst += 2;
                                } else {
                                    *reinterpret_cast<device int4*>(tiles + dst * 4) = int4(x, fst, rem, 0);
                                    dst += 1;
                                }
                            }
                        }
                        if (c > 64) oh = dst;
                        else if (c > 32) ob = dst;
                        else if (c > 16) om = dst;
                        else os = dst;
                    }
                    at += c;
                }
            }
            if (lane == 31) ntiles = os;
        } else {
            int ob = simd_prefix_exclusive_sum(b_cnt);
            for (int j = 0; j < EPL; ++j) {
                const int x = lane * EPL + j;
                if (x < E) {
                    my_base[x] += at;
                    for (int q = 0; q * BM < tot[j]; ++q) {
                        *reinterpret_cast<device int4*>(tiles + ob * 4) =
                            int4(x, at + q * BM, min(BM, tot[j] - q * BM), 0);
                        ob += 1;
                    }
                    at += tot[j];
                }
            }
            if (lane == 31) ntiles = ob;
        }
    } else {
        for (int j = 0; j < EPL; ++j) {
            const int x = lane * EPL + j;
            if (x < E) { my_base[x] += at; at += tot[j]; }
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const int p0 = b * (16 * TOPK);
const int p1 = min(P, p0 + 16 * TOPK);
for (int i = p0 + tid; i < p1; i += NT) {
    const uint e = idx[i];
    const int slot = my_base[e] + int(loc_rank[i]);
    order[slot] = i;
    inv[i] = slot;
}
if (b == 0) {
    const int maxt = (ADAPT > 0) ? (P / 32 + min(E, P)) : (P / BM + min(E, P));
    for (int row = ntiles + tid; row < maxt; row += NT)
        *reinterpret_cast<device int4*>(tiles + row * 4) = int4(-1, 0, 0, 0);
}
"""#)

    /// Split-occupancy wide-strip planner: emits LPT-bucketed `narrow` (`count <= 48`, `R=1..3`,
    /// invariant `<= min(E, P)`) and `hot` (`count > 48`, `R=4..5` UP `BM_UP=80` / `R=4..6` DOWN
    /// `BM_DN=96`, invariant `<= P / 49`) tile descriptors alongside shared `order` and `inv`.
    private static let planWideSplitKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_plan_wide_split", inputNames: ["idx"],
        outputNames: ["narrow_up", "hot_up", "narrow_dn", "hot_dn", "order", "inv"],
        source: #"""
threadgroup atomic_int counts[E];
threadgroup int n_nu, n_hu, n_nd, n_hd;
constexpr int EPL = (E + 31) / 32;
const int tid = int(thread_index_in_threadgroup);
const int nt = int(threads_per_threadgroup.x);
const int P = int(idx_shape[0]);
for (int e = tid; e < E; e += nt) atomic_store_explicit(&counts[e], 0, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int i = tid; i < P; i += nt) atomic_fetch_add_explicit(&counts[idx[i]], 1, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simdgroup_index_in_threadgroup == 0) {
    const int lane = int(thread_index_in_simdgroup);
    int tot[EPL];
    int pairs = 0;
    int nu3 = 0, nu2 = 0, nu1 = 0, hu5 = 0, hu4 = 0;
    int nd3 = 0, nd2 = 0, nd1 = 0, hd6 = 0, hd5 = 0, hd4 = 0;
    for (int j = 0; j < EPL; ++j) {
        const int x = lane * EPL + j;
        const int c = x < E ? atomic_load_explicit(&counts[x], memory_order_relaxed) : 0;
        tot[j] = c;
        pairs += c;
        if (c > 0) {
            const int qu = c / BM_UP;
            const int ru = c - qu * BM_UP;
            if constexpr (BM_UP > 64) hu5 += qu;
            else hu4 += qu;
            if (ru > 64) hu5 += 1;
            else if (ru > 48) hu4 += 1;
            else if (ru > 32) nu3 += 1;
            else if (ru > 16) nu2 += 1;
            else if (ru > 0) nu1 += 1;

            const int qd = c / BM_DN;
            const int rd = c - qd * BM_DN;
            if constexpr (BM_DN > 80) hd6 += qd;
            else if constexpr (BM_DN > 64) hd5 += qd;
            else hd4 += qd;
            if (rd > 80) hd6 += 1;
            else if (rd > 64) hd5 += 1;
            else if (rd > 48) hd4 += 1;
            else if (rd > 32) nd3 += 1;
            else if (rd > 16) nd2 += 1;
            else if (rd > 0) nd1 += 1;
        }
    }
    int at = simd_prefix_exclusive_sum(pairs);

    int onu3 = simd_prefix_exclusive_sum(nu3);
    const int t_nu3 = simd_sum(nu3);
    int onu2 = t_nu3 + simd_prefix_exclusive_sum(nu2);
    const int t_nu2 = simd_sum(nu2);
    int onu1 = t_nu3 + t_nu2 + simd_prefix_exclusive_sum(nu1);
    const int t_nu = t_nu3 + t_nu2 + simd_sum(nu1);

    int ohu5 = simd_prefix_exclusive_sum(hu5);
    const int t_hu5 = simd_sum(hu5);
    int ohu4 = t_hu5 + simd_prefix_exclusive_sum(hu4);
    const int t_hu = t_hu5 + simd_sum(hu4);

    int ond3 = simd_prefix_exclusive_sum(nd3);
    const int t_nd3 = simd_sum(nd3);
    int ond2 = t_nd3 + simd_prefix_exclusive_sum(nd2);
    const int t_nd2 = simd_sum(nd2);
    int ond1 = t_nd3 + t_nd2 + simd_prefix_exclusive_sum(nd1);
    const int t_nd = t_nd3 + t_nd2 + simd_sum(nd1);

    int ohd6 = simd_prefix_exclusive_sum(hd6);
    const int t_hd6 = simd_sum(hd6);
    int ohd5 = t_hd6 + simd_prefix_exclusive_sum(hd5);
    const int t_hd5 = simd_sum(hd5);
    int ohd4 = t_hd6 + t_hd5 + simd_prefix_exclusive_sum(hd4);
    const int t_hd = t_hd6 + t_hd5 + simd_sum(hd4);

    if (lane == 0) {
        n_nu = t_nu; n_hu = t_hu; n_nd = t_nd; n_hd = t_hd;
    }

    for (int j = 0; j < EPL; ++j) {
        const int x = lane * EPL + j;
        if (x < E) {
            atomic_store_explicit(&counts[x], at, memory_order_relaxed);
            const int c = tot[j];
            if (c > 0) {
                for (int q = 0; q * BM_UP < c; ++q) {
                    const int rem = min(BM_UP, c - q * BM_UP);
                    const int4 d = int4(x, at + q * BM_UP, rem, 0);
                    if (rem > 64) { *reinterpret_cast<device int4*>(hot_up + ohu5 * 4) = d; ++ohu5; }
                    else if (rem > 48) { *reinterpret_cast<device int4*>(hot_up + ohu4 * 4) = d; ++ohu4; }
                    else if (rem > 32) { *reinterpret_cast<device int4*>(narrow_up + onu3 * 4) = d; ++onu3; }
                    else if (rem > 16) { *reinterpret_cast<device int4*>(narrow_up + onu2 * 4) = d; ++onu2; }
                    else { *reinterpret_cast<device int4*>(narrow_up + onu1 * 4) = d; ++onu1; }
                }
                for (int q = 0; q * BM_DN < c; ++q) {
                    const int rem = min(BM_DN, c - q * BM_DN);
                    const int4 d = int4(x, at + q * BM_DN, rem, 0);
                    if (rem > 80) { *reinterpret_cast<device int4*>(hot_dn + ohd6 * 4) = d; ++ohd6; }
                    else if (rem > 64) { *reinterpret_cast<device int4*>(hot_dn + ohd5 * 4) = d; ++ohd5; }
                    else if (rem > 48) { *reinterpret_cast<device int4*>(hot_dn + ohd4 * 4) = d; ++ohd4; }
                    else if (rem > 32) { *reinterpret_cast<device int4*>(narrow_dn + ond3 * 4) = d; ++ond3; }
                    else if (rem > 16) { *reinterpret_cast<device int4*>(narrow_dn + ond2 * 4) = d; ++ond2; }
                    else { *reinterpret_cast<device int4*>(narrow_dn + ond1 * 4) = d; ++ond1; }
                }
            }
            at += c;
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int i = tid; i < P; i += nt) {
    const uint e = idx[i];
    const int slot = atomic_fetch_add_explicit(&counts[e], 1, memory_order_relaxed);
    order[slot] = i;
    inv[i] = slot;
}
const int ncap = max(2, min(E, P));
const int hcap = max(2, P / 49 + 1);
for (int row = n_nu + tid; row < ncap; row += nt)
    *reinterpret_cast<device int4*>(narrow_up + row * 4) = int4(-1, 0, 0, 0);
for (int row = n_hu + tid; row < hcap; row += nt)
    *reinterpret_cast<device int4*>(hot_up + row * 4) = int4(-1, 0, 0, 0);
for (int row = n_nd + tid; row < ncap; row += nt)
    *reinterpret_cast<device int4*>(narrow_dn + row * 4) = int4(-1, 0, 0, 0);
for (int row = n_hd + tid; row < hcap; row += nt)
    *reinterpret_cast<device int4*>(hot_dn + row * 4) = int4(-1, 0, 0, 0);
"""#)

    /// Grouped expert product on the neural accelerators, one threadgroup per
    /// (column tile, row tile), weight tiles dequantized into double-buffered
    /// threadgroup memory. UP: rows are token rows read by index, epilogue is
    /// the softcapped SwiGLU on interleaved gate/up columns, written in plan
    /// order `[P, N/2]`. Down: rows in plan order, each pair's row written at
    /// the pair's index `[P, N]`.
    static let gemmKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_gemm",
        inputNames: ["x", "tiles", "order", "w", "sc", "gs", "caps"], outputNames: ["out"],
        source: #"""
constexpr int NSG = WM * WN;
constexpr int NT = NSG * 32;
constexpr int SM = BM / WM;
constexpr int SN = BN / WN;
constexpr int TM = SM / 16;
constexpr int TN = SN / 16;
constexpr int LDW = BK + PAD;
constexpr int UPR = BK / moe::unit_values<FMT>();
constexpr int UPT = (BN * UPR + NT - 1) / NT;
constexpr int KB = K / BK;
constexpr bool USE_W32 = (WIDE32 && FMT == 1 && (BK % 32 == 0));
constexpr int WPR = BK / 32;
constexpr int WPT = USE_W32 ? ((BN * WPR + NT - 1) / NT) : 1;
constexpr bool EXACT_W32 = (USE_W32 && WPT == 1 && BN * WPR == NT);
constexpr bool EXACT_W32_2 = (USE_W32 && WPT == 2 && BN * WPR == 2 * NT && (NT % WPR == 0) && ((BN / 2) % 8 == 0));
constexpr bool EXACT_W32_ANY = EXACT_W32 || EXACT_W32_2;
constexpr bool EXACT1 = (!USE_W32 && UPT == 1 && BN * UPR == NT);
constexpr bool SWIZ = (PAD == 0 && (BK % 64 == 0));
threadgroup T ws[(SB ? 1 : 2) * BN * LDW];
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = thread_index_in_threadgroup;
const int item = int(threadgroup_position_in_grid.y);
const int4 tmeta = *reinterpret_cast<const device int4*>(tiles + item * 4);
const int expert = tmeta.x;
if (expert < 0) return;
const int start = tmeta.y;
const int count = tmeta.z;
const int n0 = int(threadgroup_position_in_grid.x) * BN;
const int sm = int(sg) / WN;
const int sn = int(sg) % WN;
constexpr int ROW_STRIDE = WM * 16;
const int r0 = sm * 16;
const int vf = count <= r0 ? 0 : min(TM, (count - r0 + ROW_STRIDE - 1) / ROW_STRIDE);
const short2 fc = moe::coord(lane);
// Rows past `count` read the tile's first row; their results are never stored.
// Empty row simdgroups (vf == 0) skip aoff/acc setup and all NAX MMAs while still
// participating in cooperative weight dequantization & barriers.
uint aoff[TM * 2];
vec<float, 8> acc[TM][TN];
if (vf > 0) {
    _Pragma("clang loop unroll(full)")
    for (int f = 0; f < TM; f++) {
        if (f < vf) {
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 2; i++) {
                const int r = r0 + f * ROW_STRIDE + fc.y + i * 8;
                const int rr = r < count ? r : 0;
                const int src = UP ? order[start + rr] / TOPK : start + rr;
                aoff[f * 2 + i] = uint(src) * uint(K) + uint(fc.x);
            }
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TN; t++) acc[f][t] = 0.0f;
        }
    }
}
const device uchar* wb = (const device uchar*)w;
moe::wunit_t<FMT> u[USE_W32 ? 1 : UPT];
moe::wunit32_t u32[WPT];
const int wrow = EXACT_W32_ANY ? (int(tid) / WPR) : (EXACT1 ? (int(tid) / UPR) : 0);
const int wc = EXACT_W32_ANY ? (int(tid) % WPR) : (EXACT1 ? (int(tid) % UPR) : 0);
const size_t grow1 = size_t(expert) * N + size_t(n0 + wrow);
const device uchar* wp_base = EXACT_W32_ANY ? (wb + grow1 * (K / 2) + size_t(wc * 16))
    : (FMT == 1 ? (wb + grow1 * (K / 2) + size_t(wc * 8))
    : (FMT == 2 ? (wb + grow1 * K + size_t(wc * 16)) : (wb + (grow1 * K + size_t(wc * 8)) * 2)));
const device uchar* scp_base = EXACT_W32_ANY ? (sc + grow1 * (K / 16) + size_t(wc * 2))
    : (FMT == 1 ? (sc + grow1 * (K / 16) + size_t(wc))
    : (FMT == 2 ? (sc + grow1 * (K / 32) + size_t((wc * 16) / 32)) : sc));
constexpr size_t W_HALF_STRIDE = size_t(BN / 2) * size_t(K / 2);
constexpr size_t SC_HALF_STRIDE = size_t(BN / 2) * size_t(K / 16);
constexpr int WS_HALF_STRIDE = SWIZ ? ((BN / 2) * (BK / 8)) : ((BN / 2) * LDW);
const int sw_w = ((wrow & 3) << 1) | ((wrow >> 2) & 1);
const int ws_off32 = SWIZ ? (wrow * (BK / 8) + ((wc * 4) ^ sw_w)) : (wrow * LDW + wc * 32);
const int ws_off = (SWIZ && EXACT1)
    ? (wrow * (BK / 8) + ((wc * 2) ^ sw_w))
    : (wrow * LDW + wc * moe::unit_values<FMT>());
if constexpr (EXACT_W32) {
    u32[0].d = *(const device uint4*)(wp_base);
    u32[0].s = *(const device ushort*)(scp_base);
    moe::store32_off<T, SWIZ, DEQ_FAST>(ws, ws_off32, u32[0]);
} else if constexpr (EXACT_W32_2) {
    u32[0].d = *(const device uint4*)(wp_base);
    u32[0].s = *(const device ushort*)(scp_base);
    u32[1].d = *(const device uint4*)(wp_base + W_HALF_STRIDE);
    u32[1].s = *(const device ushort*)(scp_base + SC_HALF_STRIDE);
    moe::store32_off<T, SWIZ, DEQ_FAST>(ws, ws_off32, u32[0]);
    moe::store32_off<T, SWIZ, DEQ_FAST>(ws, ws_off32 + WS_HALF_STRIDE, u32[1]);
} else if constexpr (USE_W32) {
    moe::fetch32_at<BN, BK, NT, N, K, WPT>(u32, wb, sc, expert, n0, 0, tid);
    moe::store32<T, BN, BK, LDW, NT, WPT, SWIZ, DEQ_FAST>(ws, u32, tid);
} else if constexpr (SWIZ && EXACT1) {
    moe::fetch_at<FMT, BK>(u[0], wp_base, scp_base, 0);
    threadgroup uint4* ws_u4 = (threadgroup uint4*)ws;
    moe::store_one<T, FMT, DEQ_FAST>(ws_u4 + ws_off, ws_u4 + (ws_off ^ 1), u[0]);
} else if constexpr (EXACT1) {
    moe::fetch_at<FMT, BK>(u[0], wp_base, scp_base, 0);
    threadgroup uint4* dst = (threadgroup uint4*)(ws + ws_off);
    moe::store_one<T, FMT, DEQ_FAST>(dst, dst + 1, u[0]);
} else if constexpr (SWIZ) {
    moe::fetch<FMT, BN, BK, NT, N, K, UPT>(u, wb, sc, expert, n0, 0, tid);
    moe::store_swiz<T, FMT, BN, BK, NT, UPT, DEQ_FAST>(ws, u, tid);
} else {
    moe::fetch<FMT, BN, BK, NT, N, K, UPT>(u, wb, sc, expert, n0, 0, tid);
    moe::store<T, FMT, BN, BK, LDW, NT, UPT, DEQ_FAST>(ws, u, tid);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const int wp_row = (sn * SN + int(fc.y)) * LDW;
const int wp_base_off = SWIZ ? wp_row : (wp_row + int(fc.x));
const int k_swiz = SWIZ
    ? (int(fc.x) ^ (((int(fc.y) & 3) << 4) | (((int(fc.y) >> 2) & 1) << 3)))
    : 0;
for (int kb = 0; kb < KB; kb++) {
    const threadgroup T* cur = SB ? ws : (ws + (kb & 1) * (BN * LDW));
    threadgroup T* nxt = SB ? ws : (ws + ((kb + 1) & 1) * (BN * LDW));
    const bool more = kb + 1 < KB;
    if (more) {
        if constexpr (EXACT_W32) {
            u32[0].d = *(const device uint4*)(wp_base + size_t((kb + 1) * (BK / 2)));
            u32[0].s = *(const device ushort*)(scp_base + size_t((kb + 1) * (BK / 16)));
        } else if constexpr (EXACT_W32_2) {
            const device uchar* wpk = wp_base + size_t((kb + 1) * (BK / 2));
            const device uchar* scpk = scp_base + size_t((kb + 1) * (BK / 16));
            u32[0].d = *(const device uint4*)(wpk);
            u32[0].s = *(const device ushort*)(scpk);
            u32[1].d = *(const device uint4*)(wpk + W_HALF_STRIDE);
            u32[1].s = *(const device ushort*)(scpk + SC_HALF_STRIDE);
        } else if constexpr (USE_W32) {
            moe::fetch32_at<BN, BK, NT, N, K, WPT>(u32, wb, sc, expert, n0, kb + 1, tid);
        } else if constexpr (EXACT1) {
            moe::fetch_at<FMT, BK>(u[0], wp_base, scp_base, kb + 1);
        } else {
            moe::fetch<FMT, BN, BK, NT, N, K, UPT>(u, wb, sc, expert, n0, (kb + 1) * BK, tid);
        }
    }
    const uint k0 = uint(kb * BK);
    if (!VF1_KK16 && vf == 1 && (BK % 32 == 0)) {
        _Pragma("clang loop unroll(disable)")
        for (int kk = 0; kk < BK; kk += 32) {
            vec<T, 8> a[2];
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < 2; h++) {
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 2; i++) {
                    const vec<T, 4> v = *(const device vec<T, 4>*)(x + (aoff[i] + k0 + uint(kk + h * 16)));
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 4; j++) a[h][i * 4 + j] = v[j];
                }
            }
            if constexpr (TN == 2) {
                vec<T, 8> b[2][2];
                const threadgroup T* w0 = SWIZ ? (cur + wp_base_off + (kk ^ k_swiz)) : (cur + wp_base_off + kk);
                const threadgroup T* w1 = SWIZ ? (cur + wp_base_off + ((kk + 16) ^ k_swiz)) : (w0 + 16);
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < 2; t++) {
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 2; i++) {
                        const vec<T, 4> p0 = *(const threadgroup vec<T, 4>*)(w0 + (t * 16 + i * 8) * LDW);
                        const vec<T, 4> p1 = *(const threadgroup vec<T, 4>*)(w1 + (t * 16 + i * 8) * LDW);
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < 4; j++) {
                            b[t][0][i * 4 + j] = p0[j];
                            b[t][1][i * 4 + j] = p1[j];
                        }
                    }
                }
                moe::mma<T, RELAX>(acc[0][0], acc[0][1], a[0], b[0][0], b[1][0]);
                moe::mma<T, RELAX>(acc[0][0], acc[0][1], a[1], b[0][1], b[1][1]);
            } else {
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < 2; h++) {
                    const int kh = kk + h * 16;
                    const threadgroup T* wbase = SWIZ ? (cur + wp_base_off + (kh ^ k_swiz)) : (cur + wp_base_off + kh);
                    _Pragma("clang loop unroll(full)")
                    for (int t = 0; t < TN; t += 2) {
                        vec<T, 8> b0, b1;
                        const threadgroup T* wp0 = wbase + t * 16 * LDW;
                        const threadgroup T* wp1 = wp0 + 16 * LDW;
                        _Pragma("clang loop unroll(full)")
                        for (int i = 0; i < 2; i++) {
                            const vec<T, 4> p0 = *(const threadgroup vec<T, 4>*)(wp0 + i * 8 * LDW);
                            const vec<T, 4> p1 = *(const threadgroup vec<T, 4>*)(wp1 + i * 8 * LDW);
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < 4; j++) { b0[i * 4 + j] = p0[j]; b1[i * 4 + j] = p1[j]; }
                        }
                        moe::mma<T, RELAX>(acc[0][t], acc[0][t + 1], a[h], b0, b1);
                    }
                }
            }
        }
    } else if (vf == TM) {
        _Pragma("clang loop unroll(disable)")
        for (int kk = 0; kk < BK; kk += 16) {
            vec<T, 8> a[TM];
            _Pragma("clang loop unroll(full)")
            for (int f = 0; f < TM; f++) {
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 2; i++) {
                    const vec<T, 4> v = *(const device vec<T, 4>*)(x + (aoff[f * 2 + i] + k0 + uint(kk)));
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 4; j++) a[f][i * 4 + j] = v[j];
                }
            }
            const threadgroup T* wbase = SWIZ ? (cur + wp_base_off + (kk ^ k_swiz)) : (cur + wp_base_off + kk);
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TN; t += 2) {
                vec<T, 8> b0, b1;
                const threadgroup T* wp0 = wbase + t * 16 * LDW;
                const threadgroup T* wp1 = wp0 + 16 * LDW;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 2; i++) {
                    const vec<T, 4> p0 = *(const threadgroup vec<T, 4>*)(wp0 + i * 8 * LDW);
                    const vec<T, 4> p1 = *(const threadgroup vec<T, 4>*)(wp1 + i * 8 * LDW);
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 4; j++) { b0[i * 4 + j] = p0[j]; b1[i * 4 + j] = p1[j]; }
                }
                _Pragma("clang loop unroll(full)")
                for (int f = 0; f < TM; f++) {
                    moe::mma<T, RELAX>(acc[f][t], acc[f][t + 1], a[f], b0, b1);
                }
            }
        }
    } else if (vf > 0) {
        if constexpr (TM > 2 || VF1_KK16 || (BK % 32 != 0)) {
            _Pragma("clang loop unroll(disable)")
            for (int kk = 0; kk < BK; kk += 16) {
                vec<T, 8> a[TM];
                _Pragma("clang loop unroll(full)")
                for (int f = 0; f < TM; f++) {
                    if (f < vf) {
                        _Pragma("clang loop unroll(full)")
                        for (int i = 0; i < 2; i++) {
                            const vec<T, 4> v = *(const device vec<T, 4>*)(x + (aoff[f * 2 + i] + k0 + uint(kk)));
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < 4; j++) a[f][i * 4 + j] = v[j];
                        }
                    }
                }
                const threadgroup T* wbase = SWIZ ? (cur + wp_base_off + (kk ^ k_swiz)) : (cur + wp_base_off + kk);
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < TN; t += 2) {
                    vec<T, 8> b0, b1;
                    const threadgroup T* wp0 = wbase + t * 16 * LDW;
                    const threadgroup T* wp1 = wp0 + 16 * LDW;
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 2; i++) {
                        const vec<T, 4> p0 = *(const threadgroup vec<T, 4>*)(wp0 + i * 8 * LDW);
                        const vec<T, 4> p1 = *(const threadgroup vec<T, 4>*)(wp1 + i * 8 * LDW);
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < 4; j++) { b0[i * 4 + j] = p0[j]; b1[i * 4 + j] = p1[j]; }
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int f = 0; f < TM; f++) {
                        if (f < vf) moe::mma<T, RELAX>(acc[f][t], acc[f][t + 1], a[f], b0, b1);
                    }
                }
            }
        }
    }
    // EARLY_DEQ: decode the prefetched tile into registers before the barrier (same
    // values, same slots); only the threadgroup stores wait for the other simdgroups' MMAs.
    constexpr bool EARLY = EARLY_DEQ && EXACT_W32_ANY;
    uint4 dq[EARLY ? WPT * 4 : 1];
    if constexpr (EARLY) {
        if (more) {
            moe::dequant32_regs<DEQ_FAST>(u32[0], dq);
            if constexpr (EXACT_W32_2) moe::dequant32_regs<DEQ_FAST>(u32[1], dq + 4);
        }
    }
    if (more) {
        if constexpr (SB) threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (EARLY) {
            moe::store32_regs<T, SWIZ>(nxt, ws_off32, dq);
            if constexpr (EXACT_W32_2) moe::store32_regs<T, SWIZ>(nxt, ws_off32 + WS_HALF_STRIDE, dq + 4);
        } else if constexpr (EXACT_W32) {
            moe::store32_off<T, SWIZ, DEQ_FAST>(nxt, ws_off32, u32[0]);
        } else if constexpr (EXACT_W32_2) {
            moe::store32_off<T, SWIZ, DEQ_FAST>(nxt, ws_off32, u32[0]);
            moe::store32_off<T, SWIZ, DEQ_FAST>(nxt, ws_off32 + WS_HALF_STRIDE, u32[1]);
        } else if constexpr (USE_W32) {
            moe::store32<T, BN, BK, LDW, NT, WPT, SWIZ, DEQ_FAST>(nxt, u32, tid);
        } else if constexpr (SWIZ && EXACT1) {
            threadgroup uint4* nxt_u4 = (threadgroup uint4*)nxt;
            moe::store_one<T, FMT, DEQ_FAST>(nxt_u4 + ws_off, nxt_u4 + (ws_off ^ 1), u[0]);
        } else if constexpr (EXACT1) {
            threadgroup uint4* dst = (threadgroup uint4*)(nxt + ws_off);
            moe::store_one<T, FMT, DEQ_FAST>(dst, dst + 1, u[0]);
        } else if constexpr (SWIZ) {
            moe::store_swiz<T, FMT, BN, BK, NT, UPT, DEQ_FAST>(nxt, u, tid);
        } else {
            moe::store<T, FMT, BN, BK, LDW, NT, UPT, DEQ_FAST>(nxt, u, tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
if (vf == 0) return;
const short2 efc = moe::coord(lane);
const float inv = FMT == 1 ? gs[expert] / 2688.0f : 1.0f;
const float gc = UP && !TABLE ? caps[0] : 1.0f;
const float uc = UP && !TABLE ? caps[1] : 1.0f;
_Pragma("clang loop unroll(full)")
for (int f = 0; f < TM; f++) {
    if (f >= vf) continue;
    _Pragma("clang loop unroll(disable)")
    for (int i = 0; i < 2; i++) {
        const int r = r0 + f * ROW_STRIDE + efc.y + i * 8;
        if (r >= count) continue;
        if constexpr (UP) {
            device T* orow = out + size_t(start + r) * (N / 2);
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TN; t++) {
                const int n = n0 + sn * SN + t * 16 + efc.x;
                const T g0 = static_cast<T>(acc[f][t][i * 4 + 0] * inv);
                const T u0 = static_cast<T>(acc[f][t][i * 4 + 1] * inv);
                const T g1 = static_cast<T>(acc[f][t][i * 4 + 2] * inv);
                const T u1 = static_cast<T>(acc[f][t][i * 4 + 3] * inv);
                vec<T, 2> o;
                if constexpr (TABLE) {
                    o[0] = static_cast<T>(caps[as_type<ushort>(g0)] * caps[65536u + as_type<ushort>(u0)]);
                    o[1] = static_cast<T>(caps[as_type<ushort>(g1)] * caps[65536u + as_type<ushort>(u1)]);
                } else {
                    o[0] = static_cast<T>(inkling_prefill_act::gate(float(g0), gc) * inkling_prefill_act::up(float(u0), uc));
                    o[1] = static_cast<T>(inkling_prefill_act::gate(float(g1), gc) * inkling_prefill_act::up(float(u1), uc));
                }
                *(device vec<T, 2>*)(orow + n / 2) = o;
            }
        } else {
            device T* orow = out + size_t(start + r) * N;
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TN; t++) {
                const int n = n0 + sn * SN + t * 16 + efc.x;
                vec<T, 4> o;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 4; j++) o[j] = static_cast<T>(acc[f][t][i * 4 + j] * inv);
                *(device vec<T, 4>*)(orow + n) = o;
            }
        }
    }
}
"""#,
        header: header + "\n" + activationHeader)

    /// `deqFastSelfCheck`: thread `g` takes scale byte `g & 255` and rotation `r = g >> 8`.
    /// MXFP8: byte `p` of the unit is `(r + 16 p) & 255` (all 256 codes at all 16 positions).
    /// NVFP4 (`r < 16`): nibble `p` is `(p + r) & 15`; the wide unit pairs the scale with
    /// `sb + 1`. `out[g]` is 0 when every old and fast BF16 word matches.
    static let deqCheckKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_deq_check", inputNames: ["dummy"], outputNames: ["out"],
        source: #"""
const uint gid = thread_position_in_grid.x;
const uint lid = thread_index_in_threadgroup;
threadgroup uint4 tg[128 * 8];
threadgroup uint4* o = tg + lid * 8;
const uint sb = gid & 255u;
const uint r = gid >> 8;
uint bad = uint(dummy[0]);
{
    uint wv[4];
    for (uint q = 0; q < 4; q++) {
        uint wq = 0u;
        for (uint b = 0; b < 4; b++) wq |= ((r + 16u * (q * 4u + b)) & 255u) << (8u * b);
        wv[q] = wq;
    }
    moe::wunit_t<2> u;
    u.d = uint4(wv[0], wv[1], wv[2], wv[3]);
    u.s = sb;
    moe::store_one<T, 2, false>(o, o + 1, u);
    moe::store_one<T, 2, true>(o + 2, o + 3, u);
    bad |= any(o[0] != o[2]) ? 1u : 0u;
    bad |= any(o[1] != o[3]) ? 2u : 0u;
}
if (r < 16u) {
    uint w0 = 0u, w1 = 0u;
    for (uint p = 0; p < 8; p++) {
        w0 |= ((p + r) & 15u) << (4u * p);
        w1 |= ((p + 8u + r) & 15u) << (4u * p);
    }
    moe::wunit_t<1> u;
    u.d = uint2(w0, w1);
    u.s = sb;
    moe::store_one<T, 1, false>(o, o + 1, u);
    moe::store_one<T, 1, true>(o + 2, o + 3, u);
    bad |= any(o[0] != o[2]) ? 4u : 0u;
    bad |= any(o[1] != o[3]) ? 8u : 0u;
    moe::wunit32_t v;
    v.d = uint4(w0, w1, w1, w0);
    v.s = ushort(sb | (((sb + 1u) & 255u) << 8));
    moe::store32_off<T, false, false>((threadgroup T*)o, 0, v);
    moe::store32_off<T, false, true>((threadgroup T*)(o + 4), 0, v);
    for (uint q = 0; q < 4; q++) bad |= any(o[q] != o[4 + q]) ? 16u : 0u;
}
out[gid] = bad;
"""#,
        header: header)

    /// Each token's rows times their route weights, summed in FP32 in ascending
    /// expert order from zero, rounded to T. One threadgroup per token sorts
    /// once and combines 8 columns per thread via 128-bit `uint4` loads/stores.
    static let combineKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_combine", inputNames: ["y", "idx", "inv", "wts"],
        outputNames: ["out"],
        source: #"""
#pragma clang fp contract(off)
const int t = int(threadgroup_position_in_grid.y);
const int tid = int(thread_index_in_threadgroup);
const int nt = int(threads_per_threadgroup.x);
threadgroup int slots[TOPK];
threadgroup float rwts[TOPK];
if constexpr (SORTED_ASC) {
    for (int k = tid; k < TOPK; k += nt) {
        slots[k] = inv[t * TOPK + k];
        rwts[k] = wts[t * TOPK + k];
    }
} else if (tid == 0) {
    uint e[TOPK];
    int ord[TOPK];
    _Pragma("clang loop unroll(full)")
    for (int s = 0; s < TOPK; s++) e[s] = idx[t * TOPK + s];
    _Pragma("clang loop unroll(full)")
    for (int s = 0; s < TOPK; s++) {
        int rank = 0;
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < TOPK; q++) rank += (e[q] < e[s] || (e[q] == e[s] && q < s)) ? 1 : 0;
        ord[rank] = s;
    }
    _Pragma("clang loop unroll(full)")
    for (int k = 0; k < TOPK; k++) {
        const int s = ord[k];
        slots[k] = inv[t * TOPK + s];
        rwts[k] = wts[t * TOPK + s];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int n = tid * 8; n < N; n += nt * 8) {
    float4 s0 = 0.0f;
    float4 s1 = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (int k = 0; k < TOPK; k++) {
        const device T* src = y + size_t(slots[k]) * N + n;
        vec<T, 4> v0, v1;
        if constexpr (sizeof(T) == 2) {
            const uint4 raw = *(const device uint4*)src;
            v0 = as_type<vec<T, 4>>(raw.xy);
            v1 = as_type<vec<T, 4>>(raw.zw);
        } else {
            v0 = *(const device vec<T, 4>*)src;
            v1 = *(const device vec<T, 4>*)(src + 4);
        }
        const float wt = rwts[k];
        float4 p0(float(v0[0]) * wt, float(v0[1]) * wt, float(v0[2]) * wt, float(v0[3]) * wt);
        float4 p1(float(v1[0]) * wt, float(v1[1]) * wt, float(v1[2]) * wt, float(v1[3]) * wt);
        s0 = s0 + p0;
        s1 = s1 + p1;
    }
    vec<T, 4> o0(static_cast<T>(s0.x), static_cast<T>(s0.y), static_cast<T>(s0.z), static_cast<T>(s0.w));
    vec<T, 4> o1(static_cast<T>(s1.x), static_cast<T>(s1.y), static_cast<T>(s1.z), static_cast<T>(s1.w));
    device T* dst = out + size_t(t) * N + n;
    if constexpr (sizeof(T) == 2) {
        *(device uint4*)dst = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
    } else {
        *(device vec<T, 4>*)dst = o0;
        *(device vec<T, 4>*)(dst + 4) = o1;
    }
}
"""#)

    /// Fused prefill MoE combine + post-MLP conv + FP32 residual + next conv state (1 barrier/chunk, contiguous y).
    static let combinePostMLPKernel = makeCombinePostMLPKernel(packedSSM: false)
    static let combinePackedPostMLPKernel = makeCombinePostMLPKernel(packedSSM: true)
    static let combinePostMLPPrefetchKernel = makeCombinePostMLPKernel(packedSSM: false, prefetch: true)
    static let combinePackedPostMLPPrefetchKernel = makeCombinePostMLPKernel(packedSSM: true, prefetch: true)
    /// 16-byte `uint4` (8 BF16 cols/thread, zero lambdas, 4-wide pipelined loads) 0-ULP variant (`REGNAX_OPT & 2`).
    static let combinePostMLPU4Kernel = makeCombinePostMLPU4Kernel(packedSSM: false)
    static let combinePackedPostMLPU4Kernel = makeCombinePostMLPU4Kernel(packedSSM: true)
    /// `PF_RES16`: the residual is `float(hid) + float(conv)` (`float(conv)` when `!ADD_HID`), from BF16 inputs.
    static let combinePostMLPU4Res16Kernel = makeCombinePostMLPU4Kernel(packedSSM: false, res16: true)
    static let combinePackedPostMLPU4Res16Kernel = makeCombinePostMLPU4Kernel(packedSSM: true, res16: true)

    /// `DARKBLOOM_INKLING2_PREFILL_MOE_COMBINE_PREFETCH=0` restores the combine + post-MLP kernel
    /// without cross-token load pipelining (default on; used when `topK <= 16`).
    static let combinePrefetchEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_MOE_COMBINE_PREFETCH")
    /// `DARKBLOOM_INKLING2_PREFILL_MOE_COMBINE_PREFETCH_CHECK=1`: the first fused call of each variant
    /// also runs the old kernel on the same inputs and prints `pfmoe check: identical|MISMATCH`
    /// to stderr (forces one eval mid-prompt; diagnostics only).
    static let combinePrefetchCheck: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_MOE_COMBINE_PREFETCH_CHECK"] == "1"
    private static let combineCheckLock = NSLock()
    nonisolated(unsafe) private static var combineChecked = Set<Int>()

    /// A/B hooks for the fused combine + post-MLP launch shape (#368: `BT = 32`, `TG = 32`; #362:
    /// `BT = 16`, `TG = 64`). `DARKBLOOM_INKLING2_PREFILL_MOE_COMBINE_BT` (1...32, default 32) and
    /// `DARKBLOOM_INKLING2_PREFILL_MOE_COMBINE_TG` (32, 64, ..., 1024, default 32). Same bits either way.
    static let combineTile: Int = {
        let value = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_MOE_COMBINE_BT"]
            .flatMap(Int.init) ?? 16
        return (1 ... 32).contains(value) ? value : 16
    }()
    static let combineThreads: Int = {
        let value = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_MOE_COMBINE_TG"]
            .flatMap(Int.init) ?? 64
        return (32 ... 1024).contains(value) && value % 32 == 0 ? value : 64
    }()

    /// Compares both outputs (`out` and the full `next`, packed half included) bit for bit, once
    /// per kernel variant (packed SSM store x previous conv state).
    private static func checkCombinePrefetch(variant: Int, _ fast: [MLXArray], _ base: [MLXArray]) {
        let first: Bool = combineCheckLock.withLock { combineChecked.insert(variant).inserted }
        guard first else { return }
        let same = zip(fast, base).allSatisfy { a, b in
            a.shape == b.shape && a.dtype == b.dtype
                && (a.view(dtype: .uint16) .== b.view(dtype: .uint16)).all().item(Bool.self)
        }
        let shape = fast.map { "\($0.shape)" }.joined(separator: " ")
        FileHandle.standardError.write(
            Data("pfmoe check: \(same ? "identical" : "MISMATCH") variant=\(variant) \(shape)\n".utf8))
    }

    private static func makeCombinePostMLPKernel(packedSSM: Bool, prefetch: Bool = false) -> MLXFast.MLXFastKernel {
        let store = packedSSM ? """
    for (int r = 0; r < HM; ++r) {
            const size_t offset = size_t(b * HM + r) * N + n;
            device T* packed = next + size_t(b * HM + r) * (2 * N) + n;
            *(device vec<T, 4>*)packed = *(const device vec<T, 4>*)(attNext + offset);
            *(device vec<T, 4>*)(packed + N) = win[r];
        }
    """ : """
    for (int r = 0; r < HM; ++r) *(device vec<T, 4>*)(next + size_t(b * HM + r) * N + n) = win[r];
    """
        // Prefetch (host-gated to TOPK <= 16): the tokens a thread combines are u = 0 ... nSort - 1
        // in order (warm-up rows [tok0, t0), then [t0, tEnd)), so token u + 1's projected rows and
        // residual are loaded before token u is summed. The sum (takeTok) is combineTok's TOPK <= 16
        // arithmetic verbatim on the same loaded values, and the conv/residual expressions are
        // unchanged under the same `fp contract(off)`: bit-identical. Prefetches stay inside the
        // filled s_row range (u + 1 < nSort) and the chunk (t + 1 < tEnd).
        let prefetchDecl = prefetch ? """

    // Token u + 1's rows load while token u is summed.
    vec<T, 4> pv[TOPK];
    float pw[TOPK];
    int pu = -1;
    auto fetchTok = [&](int u) {
        const int base = u * TOPK;
        _Pragma("clang loop unroll(full)")
        for (int k = 0; k < TOPK; ++k) {
            pv[k] = *(const device vec<T, 4>*)(y + size_t(s_row[base + k]) * N + n);
            pw[k] = s_wt[base + k];
        }
        pu = u;
    };
    auto takeTok = [&](int u) -> vec<T, 4> {
        if (u != pu) fetchTok(u);
        vec<T, 4> vv[TOPK];
        float ww[TOPK];
        _Pragma("clang loop unroll(full)")
        for (int k = 0; k < TOPK; ++k) { vv[k] = pv[k]; ww[k] = pw[k]; }
        if (u + 1 < nSort) fetchTok(u + 1);
        float4 s = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (int k = 0; k < TOPK; ++k) {
            const float wt = ww[k];
            s = s + float4(float(vv[k][0]) * wt, float(vv[k][1]) * wt, float(vv[k][2]) * wt, float(vv[k][3]) * wt);
        }
        return vec<T, 4>(static_cast<T>(s.x), static_cast<T>(s.y), static_cast<T>(s.z), static_cast<T>(s.w));
    };
    fetchTok(0);
    """ : ""
        let warmTok = prefetch ? "takeTok" : "combineTok"
        let loopHead = prefetch ? """
    float4 resNext = *(const device float4*)(res + size_t(b * L + t0) * N + n);
    for (int t = t0; t < tEnd; ++t) {
        const int gt = b * L + t;
        const float4 resCur = resNext;
        if (t + 1 < tEnd) resNext = *(const device float4*)(res + size_t(gt + 1) * N + n);
        const vec<T, 4> curT = takeTok(t - tok0);
    """ : """
    for (int t = t0; t < tEnd; ++t) {
        const int gt = b * L + t;
        const vec<T, 4> curT = combineTok(t - tok0);
    """
        let resValue = prefetch ? "resCur" : "*(const device float4*)(res + size_t(gt) * N + n)"
        let baseName = packedSSM ? "inkling2_moe_prefill_combine_packed_post_mlp" : "inkling2_moe_prefill_combine_post_mlp"
        return MLXFast.metalKernel(
            name: prefetch ? baseName + "_pf" : baseName,
            inputNames: ["y", "idx", "inv", "wts", "prev", "taps", "res"] + (packedSSM ? ["attNext"] : []),
            outputNames: ["out", "next"],
            source: #"""
#pragma clang fp contract(off)
const int B = res_shape[0], L = res_shape[1], n = int(thread_position_in_grid.x) * 4;
const int tid = int(thread_index_in_threadgroup), nt = int(threads_per_threadgroup.x);
const int chunks = (L + BT - 1) / BT, cy = int(threadgroup_position_in_grid.y);
const int b = cy / chunks, chunk = cy - b * chunks;
if (b >= B) return;
const int t0 = chunk * BT, tEnd = min(L, t0 + BT);
constexpr int HM = KCONV - 1;
const float div = as_type<float>(DIV);
const int tok0 = max(0, t0 - HM), nSort = tEnd - tok0;
threadgroup int s_row[(BT + HM) * TOPK];
threadgroup float s_wt[(BT + HM) * TOPK];
if constexpr (SORTED_ASC) {
    const int baseTok = (b * L + tok0) * TOPK;
    const int nPairs = nSort * TOPK;
    if (((baseTok & 3) == 0) && ((nPairs & 3) == 0)
        && ((reinterpret_cast<ulong>(inv) & 15ul) == 0ul)
        && ((reinterpret_cast<ulong>(wts) & 15ul) == 0ul)) {
        const int nVec4 = nPairs >> 2;
        for (int p = tid; p < nVec4; p += nt) {
            const int off = p << 2;
            *(threadgroup int4*)(s_row + off) = *(const device int4*)(inv + baseTok + off);
            *(threadgroup float4*)(s_wt + off) = *(const device float4*)(wts + baseTok + off);
        }
    } else {
        for (int p = tid; p < nPairs; p += nt) {
            s_row[p] = inv[baseTok + p];
            s_wt[p] = wts[baseTok + p];
        }
    }
} else {
    for (int p = tid; p < nSort * TOPK; p += nt) {
        const int u = p / TOPK, s = p - u * TOPK, gt = b * L + tok0 + u;
        const uint myE = idx[gt * TOPK + s];
        int rank = 0;
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < TOPK; ++q) { const uint eq = idx[gt * TOPK + q]; rank += (eq < myE || (eq == myE && q < s)) ? 1 : 0; }
        s_row[u * TOPK + rank] = inv[gt * TOPK + s];
        s_wt[u * TOPK + rank] = wts[gt * TOPK + s];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (n >= N) return;
float4 tap[KCONV];
if constexpr (KCONV == 4) {
    const vec<TW, 4> c0 = *(const device vec<TW, 4>*)(taps + (n + 0) * 4), c1 = *(const device vec<TW, 4>*)(taps + (n + 1) * 4);
    const vec<TW, 4> c2 = *(const device vec<TW, 4>*)(taps + (n + 2) * 4), c3 = *(const device vec<TW, 4>*)(taps + (n + 3) * 4);
    tap[0] = float4(float(c0[0]), float(c1[0]), float(c2[0]), float(c3[0]));
    tap[1] = float4(float(c0[1]), float(c1[1]), float(c2[1]), float(c3[1]));
    tap[2] = float4(float(c0[2]), float(c1[2]), float(c2[2]), float(c3[2]));
    tap[3] = float4(float(c0[3]), float(c1[3]), float(c2[3]), float(c3[3]));
} else {
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < KCONV; ++j) tap[j] = float4(float(taps[(n+0)*KCONV+j]), float(taps[(n+1)*KCONV+j]), float(taps[(n+2)*KCONV+j]), float(taps[(n+3)*KCONV+j]));
}
auto combineTok = [&](int u) -> vec<T, 4> {
    const int base = u * TOPK;
    float4 s = 0.0f;
    if constexpr (TOPK <= 16) {
        vec<T, 4> vv[TOPK];
        float ww[TOPK];
        _Pragma("clang loop unroll(full)")
        for (int k = 0; k < TOPK; ++k) {
            vv[k] = *(const device vec<T, 4>*)(y + size_t(s_row[base + k]) * N + n);
            ww[k] = s_wt[base + k];
        }
        _Pragma("clang loop unroll(full)")
        for (int k = 0; k < TOPK; ++k) {
            const float wt = ww[k];
            s = s + float4(float(vv[k][0]) * wt, float(vv[k][1]) * wt, float(vv[k][2]) * wt, float(vv[k][3]) * wt);
        }
    } else {
        for (int k = 0; k < TOPK; ++k) {
            const vec<T, 4> v = *(const device vec<T, 4>*)(y + size_t(s_row[base + k]) * N + n);
            const float wt = s_wt[base + k];
            s = s + float4(float(v[0]) * wt, float(v[1]) * wt, float(v[2]) * wt, float(v[3]) * wt);
        }
    }
    return vec<T, 4>(static_cast<T>(s.x), static_cast<T>(s.y), static_cast<T>(s.z), static_cast<T>(s.w));
};\#(prefetchDecl)
vec<T, 4> win[HM];
_Pragma("clang loop unroll(disable)")
for (int h = 0; h < HM; ++h) {
    const int r = t0 + h;
    win[h] = r < HM ? (HAS_PREV ? *(const device vec<T, 4>*)(prev + size_t(b * HM + r) * N + n) : vec<T, 4>(T(0))) : \#(warmTok)(r - HM - tok0);
}
\#(loopHead)
    const float4 cur = float4(float(curT[0]), float(curT[1]), float(curT[2]), float(curT[3]));
    float4 acc = float4(float(win[0][0]), float(win[0][1]), float(win[0][2]), float(win[0][3])) * tap[0];
    _Pragma("clang loop unroll(full)")
    for (int j = 1; j < HM; ++j) acc = acc + float4(float(win[j][0]), float(win[j][1]), float(win[j][2]), float(win[j][3])) * tap[j];
    acc = acc + (cur * tap[HM]);
    const float4 cs = (acc + cur) / div;
    const float4 rd = float4(float(static_cast<T>(cs.x)), float(static_cast<T>(cs.y)), float(static_cast<T>(cs.z)), float(static_cast<T>(cs.w)));
    const float4 ad = \#(resValue) + rd;
    *(device vec<T, 4>*)(out + size_t(gt) * N + n) = vec<T, 4>(static_cast<T>(ad.x), static_cast<T>(ad.y), static_cast<T>(ad.z), static_cast<T>(ad.w));
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < HM - 1; ++j) win[j] = win[j + 1];
    win[HM - 1] = curT;
}
if (tEnd == L) {
    _Pragma("clang loop unroll(full)")
    \#(store)
}
"""#)
    }

    private static func makeCombinePostMLPU4Kernel(packedSSM: Bool, res16: Bool = false) -> MLXFast.MLXFastKernel {
        let store = packedSSM ? """
    for (int r = 0; r < HM; ++r) {
        const size_t offset = size_t(b * HM + r) * N + n;
        device T* packed = next + size_t(b * HM + r) * (2 * N) + n;
        *(device uint4*)packed = *(const device uint4*)(attNext + offset);
        *(device uint4*)(packed + N) = uint4(as_type<uint2>(win0[r]), as_type<uint2>(win1[r]));
    }
""" : """
    for (int r = 0; r < HM; ++r) {
        *(device uint4*)(next + size_t(b * HM + r) * N + n) = uint4(as_type<uint2>(win0[r]), as_type<uint2>(win1[r]));
    }
"""
        // Same FP32 add as `rm_pac`'s `val=float(hid[off])+val`.
        let resLoad = res16 ? """
    const uint4 cu = *(const device uint4*)(conv + size_t(gt) * N + n);
    const vec<T, 4> cx0 = as_type<vec<T, 4>>(cu.xy), cx1 = as_type<vec<T, 4>>(cu.zw);
    float4 res0 = float4(float(cx0[0]), float(cx0[1]), float(cx0[2]), float(cx0[3]));
    float4 res1 = float4(float(cx1[0]), float(cx1[1]), float(cx1[2]), float(cx1[3]));
    if constexpr (ADD_HID) {
        const uint4 hu = *(const device uint4*)(hid + size_t(gt) * N + n);
        const vec<T, 4> hx0 = as_type<vec<T, 4>>(hu.xy), hx1 = as_type<vec<T, 4>>(hu.zw);
        res0 = float4(float(hx0[0]), float(hx0[1]), float(hx0[2]), float(hx0[3])) + res0;
        res1 = float4(float(hx1[0]), float(hx1[1]), float(hx1[2]), float(hx1[3])) + res1;
    }

""" : """
    const float4 res0 = *(const device float4*)(res + size_t(gt) * N + n);
    const float4 res1 = *(const device float4*)(res + size_t(gt) * N + n + 4);

"""
        let resName = res16 ? "conv" : "res"
        return MLXFast.metalKernel(
            name: (packedSSM
                ? "inkling2_moe_prefill_combine_packed_post_mlp_u4"
                : "inkling2_moe_prefill_combine_post_mlp_u4") + (res16 ? "_r16" : ""),
            inputNames: ["y", "idx", "inv", "wts", "prev", "taps"] + (res16 ? ["conv", "hid"] : ["res"])
                + (packedSSM ? ["attNext"] : []),
            outputNames: ["out", "next"],
            source: #"""
#pragma clang fp contract(off)
const int B = \#(resName)_shape[0], L = \#(resName)_shape[1], n = int(thread_position_in_grid.x) * 8;
const int tid = int(thread_index_in_threadgroup), nt = int(threads_per_threadgroup.x);
const int chunks = (L + BT - 1) / BT, cy = int(threadgroup_position_in_grid.y);
const int b = cy / chunks, chunk = cy - b * chunks;
if (b >= B) return;
const int t0 = chunk * BT, tEnd = min(L, t0 + BT);
constexpr int HM = KCONV - 1;
const float div = as_type<float>(DIV);
const int tok0 = max(0, t0 - HM), nSort = tEnd - tok0;
threadgroup int s_row[(BT + HM) * TOPK];
threadgroup float s_wt[(BT + HM) * TOPK];
if constexpr (SORTED_ASC) {
    const int baseTok = (b * L + tok0) * TOPK;
    const int nPairs = nSort * TOPK;
    if (((baseTok & 3) == 0) && ((nPairs & 3) == 0)
        && ((reinterpret_cast<ulong>(inv) & 15ul) == 0ul)
        && ((reinterpret_cast<ulong>(wts) & 15ul) == 0ul)) {
        const int nVec4 = nPairs >> 2;
        for (int p = tid; p < nVec4; p += nt) {
            const int off = p << 2;
            *(threadgroup int4*)(s_row + off) = *(const device int4*)(inv + baseTok + off);
            *(threadgroup float4*)(s_wt + off) = *(const device float4*)(wts + baseTok + off);
        }
    } else {
        for (int p = tid; p < nPairs; p += nt) {
            s_row[p] = inv[baseTok + p];
            s_wt[p] = wts[baseTok + p];
        }
    }
} else {
    for (int p = tid; p < nSort * TOPK; p += nt) {
        const int u = p / TOPK, s = p - u * TOPK, gt = b * L + tok0 + u;
        const uint myE = idx[gt * TOPK + s];
        int rank = 0;
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < TOPK; ++q) { const uint eq = idx[gt * TOPK + q]; rank += (eq < myE || (eq == myE && q < s)) ? 1 : 0; }
        s_row[u * TOPK + rank] = inv[gt * TOPK + s];
        s_wt[u * TOPK + rank] = wts[gt * TOPK + s];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (n >= N) return;
float4 tap0[KCONV], tap1[KCONV];
if constexpr (KCONV == 4) {
    const vec<TW, 4> c0 = *(const device vec<TW, 4>*)(taps + (n + 0) * 4), c1 = *(const device vec<TW, 4>*)(taps + (n + 1) * 4);
    const vec<TW, 4> c2 = *(const device vec<TW, 4>*)(taps + (n + 2) * 4), c3 = *(const device vec<TW, 4>*)(taps + (n + 3) * 4);
    const vec<TW, 4> c4 = *(const device vec<TW, 4>*)(taps + (n + 4) * 4), c5 = *(const device vec<TW, 4>*)(taps + (n + 5) * 4);
    const vec<TW, 4> c6 = *(const device vec<TW, 4>*)(taps + (n + 6) * 4), c7 = *(const device vec<TW, 4>*)(taps + (n + 7) * 4);
    tap0[0] = float4(float(c0[0]), float(c1[0]), float(c2[0]), float(c3[0]));
    tap0[1] = float4(float(c0[1]), float(c1[1]), float(c2[1]), float(c3[1]));
    tap0[2] = float4(float(c0[2]), float(c1[2]), float(c2[2]), float(c3[2]));
    tap0[3] = float4(float(c0[3]), float(c1[3]), float(c2[3]), float(c3[3]));
    tap1[0] = float4(float(c4[0]), float(c5[0]), float(c6[0]), float(c7[0]));
    tap1[1] = float4(float(c4[1]), float(c5[1]), float(c6[1]), float(c7[1]));
    tap1[2] = float4(float(c4[2]), float(c5[2]), float(c6[2]), float(c7[2]));
    tap1[3] = float4(float(c4[3]), float(c5[3]), float(c6[3]), float(c7[3]));
} else {
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < KCONV; ++j) {
        tap0[j] = float4(float(taps[(n+0)*KCONV+j]), float(taps[(n+1)*KCONV+j]), float(taps[(n+2)*KCONV+j]), float(taps[(n+3)*KCONV+j]));
        tap1[j] = float4(float(taps[(n+4)*KCONV+j]), float(taps[(n+5)*KCONV+j]), float(taps[(n+6)*KCONV+j]), float(taps[(n+7)*KCONV+j]));
    }
}
vec<T, 4> win0[HM], win1[HM];
_Pragma("clang loop unroll(disable)")
for (int h = 0; h < HM; ++h) {
    const int r = t0 + h;
    if (r < HM) {
        if constexpr (HAS_PREV) {
            const uint4 pv = *(const device uint4*)(prev + size_t(b * HM + r) * N + n);
            win0[h] = as_type<vec<T, 4>>(pv.xy);
            win1[h] = as_type<vec<T, 4>>(pv.zw);
        } else {
            win0[h] = vec<T, 4>(T(0));
            win1[h] = vec<T, 4>(T(0));
        }
    } else {
        const int base = (r - HM - tok0) * TOPK;
        float4 s0 = 0.0f, s1 = 0.0f;
        for (int kb = 0; kb < TOPK; kb += 4) {
            uint4 rv[4]; float wv[4];
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; ++j) {
                const int k = kb + j;
                if (k < TOPK) {
                    rv[j] = *(const device uint4*)(y + size_t(s_row[base + k]) * N + n);
                    wv[j] = s_wt[base + k];
                }
            }
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; ++j) {
                if (kb + j < TOPK) {
                    const vec<T, 4> v0 = as_type<vec<T, 4>>(rv[j].xy), v1 = as_type<vec<T, 4>>(rv[j].zw);
                    const float wt = wv[j];
                    s0 = s0 + float4(float(v0[0]) * wt, float(v0[1]) * wt, float(v0[2]) * wt, float(v0[3]) * wt);
                    s1 = s1 + float4(float(v1[0]) * wt, float(v1[1]) * wt, float(v1[2]) * wt, float(v1[3]) * wt);
                }
            }
        }
        win0[h] = vec<T, 4>(static_cast<T>(s0.x), static_cast<T>(s0.y), static_cast<T>(s0.z), static_cast<T>(s0.w));
        win1[h] = vec<T, 4>(static_cast<T>(s1.x), static_cast<T>(s1.y), static_cast<T>(s1.z), static_cast<T>(s1.w));
    }
}
for (int t = t0; t < tEnd; ++t) {
    const int gt = b * L + t;
    const int base = (t - tok0) * TOPK;
\#(resLoad)    float4 s0 = 0.0f, s1 = 0.0f;
    for (int kb = 0; kb < TOPK; kb += 4) {
        uint4 rv[4]; float wv[4];
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 4; ++j) {
            const int k = kb + j;
            if (k < TOPK) {
                rv[j] = *(const device uint4*)(y + size_t(s_row[base + k]) * N + n);
                wv[j] = s_wt[base + k];
            }
        }
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 4; ++j) {
            if (kb + j < TOPK) {
                const vec<T, 4> v0 = as_type<vec<T, 4>>(rv[j].xy), v1 = as_type<vec<T, 4>>(rv[j].zw);
                const float wt = wv[j];
                s0 = s0 + float4(float(v0[0]) * wt, float(v0[1]) * wt, float(v0[2]) * wt, float(v0[3]) * wt);
                s1 = s1 + float4(float(v1[0]) * wt, float(v1[1]) * wt, float(v1[2]) * wt, float(v1[3]) * wt);
            }
        }
    }
    const vec<T, 4> cur0T = vec<T, 4>(static_cast<T>(s0.x), static_cast<T>(s0.y), static_cast<T>(s0.z), static_cast<T>(s0.w));
    const vec<T, 4> cur1T = vec<T, 4>(static_cast<T>(s1.x), static_cast<T>(s1.y), static_cast<T>(s1.z), static_cast<T>(s1.w));
    const float4 cur0 = float4(float(cur0T[0]), float(cur0T[1]), float(cur0T[2]), float(cur0T[3]));
    const float4 cur1 = float4(float(cur1T[0]), float(cur1T[1]), float(cur1T[2]), float(cur1T[3]));
    float4 acc0 = float4(float(win0[0][0]), float(win0[0][1]), float(win0[0][2]), float(win0[0][3])) * tap0[0];
    float4 acc1 = float4(float(win1[0][0]), float(win1[0][1]), float(win1[0][2]), float(win1[0][3])) * tap1[0];
    _Pragma("clang loop unroll(full)")
    for (int j = 1; j < HM; ++j) {
        acc0 = acc0 + float4(float(win0[j][0]), float(win0[j][1]), float(win0[j][2]), float(win0[j][3])) * tap0[j];
        acc1 = acc1 + float4(float(win1[j][0]), float(win1[j][1]), float(win1[j][2]), float(win1[j][3])) * tap1[j];
    }
    acc0 = acc0 + (cur0 * tap0[HM]);
    acc1 = acc1 + (cur1 * tap1[HM]);
    const float4 cs0 = (acc0 + cur0) / div;
    const float4 cs1 = (acc1 + cur1) / div;
    const float4 rd0 = float4(float(static_cast<T>(cs0.x)), float(static_cast<T>(cs0.y)), float(static_cast<T>(cs0.z)), float(static_cast<T>(cs0.w)));
    const float4 rd1 = float4(float(static_cast<T>(cs1.x)), float(static_cast<T>(cs1.y)), float(static_cast<T>(cs1.z)), float(static_cast<T>(cs1.w)));
    const float4 ad0 = res0 + rd0;
    const float4 ad1 = res1 + rd1;
    const vec<T, 4> o0 = vec<T, 4>(static_cast<T>(ad0.x), static_cast<T>(ad0.y), static_cast<T>(ad0.z), static_cast<T>(ad0.w));
    const vec<T, 4> o1 = vec<T, 4>(static_cast<T>(ad1.x), static_cast<T>(ad1.y), static_cast<T>(ad1.z), static_cast<T>(ad1.w));
    *(device uint4*)(out + size_t(gt) * N + n) = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < HM - 1; ++j) { win0[j] = win0[j + 1]; win1[j] = win1[j + 1]; }
    win0[HM - 1] = cur0T;
    win1[HM - 1] = cur1T;
}
if (tEnd == L) {
    _Pragma("clang loop unroll(full)")
    \#(store)
}
"""#)
    }

    /// Ends with a newline: MLX appends the kernel signature right after it.
    static let header = #"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
namespace moe {
using namespace metal;

// 16x16 fragment layout of matmul2d's cooperative tensors: lane holds rows fm, fm + 8 and
// columns fn .. fn + 3; element i is row (i >> 2) * 8, column i % 4.
inline short2 coord(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = (qid & 4) | short((lane >> 1) & 3);
    const short fn = short(((qid & 2) | short(lane & 1)) * 4);
    return short2(fn, fm);
}

// C[16 x 32] += A[16 x 16] * B^T, B stored [n][k] as two 16 x 16 fragments (n 0-15, 16-31).
template <typename AT, bool RELAXED>
inline void mma(thread vec<float, 8>& c0, thread vec<float, 8>& c1, thread const vec<AT, 8>& a,
                thread const vec<AT, 8>& b0, thread const vec<AT, 8>& b1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, RELAXED, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ta = op.template get_left_input_cooperative_tensor<AT, AT, float>();
    auto tb = op.template get_right_input_cooperative_tensor<AT, AT, float>();
    auto tc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ta)>, metal::remove_addrspace_t<decltype(tb)>, float>();
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < 8; i++) { ta[i] = a[i]; tb[i] = b0[i]; tb[8 + i] = b1[i]; tc[i] = c0[i]; tc[8 + i] = c1[i]; }
    op.run(ta, tb, tc);
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < 8; i++) { c0[i] = tc[i]; c1[i] = tc[8 + i]; }
}

// E4M3 byte -> float (exact; no NaN codes in the checkpoint).
inline float e4m3(uint b) {
    const uint e = (b >> 3) & 15u;
    const uint m = b & 7u;
    const float v = e != 0u ? as_type<float>(((e + 120u) << 23) | (m << 20)) : float(m) * 0.001953125f;
    return (b & 0x80u) != 0u ? -v : v;
}

// Two E4M3 bytes in the low byte of each 16-bit half of t, as FP32 pairs times 2^-8 (exact; no NaN codes).
inline float2 e4m3_pair(uint t) {
    const uint h = ((t & 0x007F007Fu) << 7) | ((t & 0x00800080u) << 8);
    return float2(as_type<half2>(h));
}

// Two bf16 values (exact products) packed little end first.
inline uint pack2(float lo, float hi) {
    return (as_type<uint>(hi) & 0xFFFF0000u) | (as_type<uint>(lo) >> 16);
}

// Dequantize 8 NVFP4 nibbles in `w` scaled by pre-multiplied `s14` into 4 packed bf16 pairs (exact).
inline uint4 dequant8_nvfp4(uint w, float s14) {
    const float2 a0 = float2(as_type<half2>(((w & 0x00080008u) << 12) | ((w & 0x00070007u) << 9))) * s14;
    const float2 a1 = float2(as_type<half2>(((w & 0x00800080u) << 8)  | ((w & 0x00700070u) << 5))) * s14;
    const float2 a2 = float2(as_type<half2>(((w & 0x08000800u) << 4)  | ((w & 0x07000700u) << 1))) * s14;
    const float2 a3 = float2(as_type<half2>((w & 0x80008000u)         | ((w & 0x70007000u) >> 3))) * s14;
    return uint4(pack2(a0.x, a1.x), pack2(a2.x, a3.x), pack2(a0.y, a1.y), pack2(a2.y, a3.y));
}

// DEQ_FAST (DARKBLOOM_INKLING2_PREFILL_DEQ_FAST): the same bits with fewer ALU ops, checked
// exhaustively at load (deqCheckKernel). `hi` is an exact product of at most 6 (NVFP4) or 4
// (MXFP8, normal range) significant bits, so its low 16 bits are zero: no mask before the OR.
inline uint pack2x(float lo, float hi) {
    return as_type<uint>(hi) | (as_type<uint>(lo) >> 16);
}

// Nibble s|e1 e0 m at bits 9..12 of each half; + 0x7000 carries the sign bit 12 into bit 15
// (bits 12..14 cleared) or sets bits 12..14 that the mask drops: one op fewer than
// ((w & sign) << a) | ((w & mag) << b), no carry across halves (max 0x8E00).
inline uint4 dequant8_nvfp4_fast(uint w, float s14) {
    const float2 a0 = float2(as_type<half2>((((w << 9) & 0x1E001E00u) + 0x70007000u) & 0x8E008E00u)) * s14;
    const float2 a1 = float2(as_type<half2>((((w << 5) & 0x1E001E00u) + 0x70007000u) & 0x8E008E00u)) * s14;
    const float2 a2 = float2(as_type<half2>((((w << 1) & 0x1E001E00u) + 0x70007000u) & 0x8E008E00u)) * s14;
    const float2 a3 = float2(as_type<half2>((w & 0x80008000u) | ((w & 0x70007000u) >> 3))) * s14;
    return uint4(pack2x(a0.x, a1.x), pack2x(a2.x, a3.x), pack2x(a0.y, a1.y), pack2x(a2.y, a3.y));
}

template <bool FAST>
inline uint4 dequant8_nvfp4_sel(uint w, float s14) {
    if constexpr (FAST) return dequant8_nvfp4_fast(w, s14);
    else return dequant8_nvfp4(w, s14);
}

// Four E4M3 bytes of `word` times the E8M0 factor `s` (10 <= sb < 247: one multiply, normal
// results) as two packed bf16 pairs; the byte trick mirrors dequant8_nvfp4_fast (bit 14 -> 15).
inline uint2 dequant4_mxfp8_fast(uint word, float s) {
    const float2 a0 = float2(as_type<half2>((((word << 7) & 0x7F807F80u) + 0x40004000u) & 0xBF80BF80u)) * s;
    const float2 a1 = float2(as_type<half2>((((word >> 1) & 0x7F807F80u) + 0x40004000u) & 0xBF80BF80u)) * s;
    return uint2(pack2x(a0.x, a1.x), pack2x(a0.y, a1.y));
}

// One unit of a weight tile: NVFP4 16 values (8 bytes + E4M3 scale), MXFP8 16 values
// (16 bytes + E8M0 scale of their 32-value group), dense 8 values (16 bytes).
template <int FMT> struct wunit_t { uint4 d; uint s; };
template <> struct wunit_t<1> { uint2 d; uint s; };
template <> struct wunit_t<0> { uint4 d; };

template <int FMT>
constexpr int unit_values() { return FMT == 0 ? 8 : 16; }

template <int FMT, int BK>
inline void fetch_at(thread wunit_t<FMT>& u, const device uchar* wp, const device uchar* scp, int kb) {
    if constexpr (FMT == 1) {
        u.d = *(const device uint2*)(wp + size_t(kb * (BK / 2)));
        u.s = scp[kb * (BK / 16)];
    } else if constexpr (FMT == 2) {
        u.d = *(const device uint4*)(wp + size_t(kb * BK));
        u.s = scp[kb * (BK / 32)];
    } else {
        u.d = *(const device uint4*)(wp + size_t(kb * BK * 2));
    }
}

// Device -> registers for W[expert, n0 .. n0 + BN, k0 .. k0 + BK].
template <int FMT, int BN, int BK, int NT, int N, int K, int UPT>
inline void fetch(thread wunit_t<FMT>* u, const device uchar* w, const device uchar* sc, int expert, int n0,
                  int k0, uint tid) {
    constexpr int UPR = BK / unit_values<FMT>();
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < UPT; j++) {
        const int q = int(tid) + j * NT;
        if (BN * UPR % NT != 0 && q >= BN * UPR) break;
        const int row = q / UPR;
        const int c = q % UPR;
        const size_t grow = size_t(expert) * N + size_t(n0 + row);
        if constexpr (FMT == 1) {
            u[j].d = *(const device uint2*)(w + grow * (K / 2) + size_t(k0 / 2 + c * 8));
            u[j].s = sc[grow * (K / 16) + size_t(k0 / 16 + c)];
        } else if constexpr (FMT == 2) {
            u[j].d = *(const device uint4*)(w + grow * K + size_t(k0 + c * 16));
            u[j].s = sc[grow * (K / 32) + size_t((k0 + c * 16) / 32)];
        } else {
            u[j].d = *(const device uint4*)(w + (grow * K + size_t(k0 + c * 8)) * 2);
        }
    }
}

// Registers -> exact bf16 in ws (block scales applied; NVFP4 global scale left for epilogue).
// FAST: bf16 T only (the caller sets DEQ_FAST only for bf16 inputs).
template <typename T, int FMT, bool FAST = false>
inline void store_one(threadgroup uint4* dst0, threadgroup uint4* dst1, thread const wunit_t<FMT>& u) {
    if constexpr (FMT == 1) {
        const uint sb = u.s;
        const float s14 = float(as_type<half>(ushort(((sb & 0x7Fu) << 7) | ((sb & 0x80u) << 8)))) * 4194304.0f;
        *dst0 = dequant8_nvfp4_sel<FAST>(u.d.x, s14);
        *dst1 = dequant8_nvfp4_sel<FAST>(u.d.y, s14);
    } else if constexpr (FMT == 2) {
        const uint sb = u.s;
        if constexpr (FAST) {
            // 10 <= sb < 247: pre == 1 and every nonzero product is a normal float (>= 2^-126).
            if (sb - 10u < 237u) {
                const float sf = as_type<float>((sb + 8u) << 23);
                const uint2 q0 = dequant4_mxfp8_fast(u.d.x, sf);
                const uint2 q1 = dequant4_mxfp8_fast(u.d.y, sf);
                const uint2 q2 = dequant4_mxfp8_fast(u.d.z, sf);
                const uint2 q3 = dequant4_mxfp8_fast(u.d.w, sf);
                *dst0 = uint4(q0.x, q0.y, q1.x, q1.y);
                *dst1 = uint4(q2.x, q2.y, q3.x, q3.y);
                return;
            }
        }
        const float pre = sb < 247u ? 1.0f : 256.0f;
        const float s = sb < 247u ? as_type<float>((sb + 8u) << 23) : as_type<float>(sb << 23);
        _Pragma("clang loop unroll(full)")
        for (int hi = 0; hi < 2; hi++) {
            uint p[4];
            _Pragma("clang loop unroll(full)")
            for (int q2 = 0; q2 < 2; q2++) {
                const int q4 = hi * 2 + q2;
                const uint word = q4 == 0 ? u.d.x : (q4 == 1 ? u.d.y : (q4 == 2 ? u.d.z : u.d.w));
                const float2 a0 = (e4m3_pair(word) * pre) * s;
                const float2 a1 = (e4m3_pair(word >> 8) * pre) * s;
                p[q2 * 2 + 0] = as_type<uint>(vec<T, 2>(static_cast<T>(a0.x), static_cast<T>(a1.x)));
                p[q2 * 2 + 1] = as_type<uint>(vec<T, 2>(static_cast<T>(a0.y), static_cast<T>(a1.y)));
            }
            *(hi == 0 ? dst0 : dst1) = uint4(p[0], p[1], p[2], p[3]);
        }
    } else {
        *dst0 = u.d;
    }
}

template <typename T, int FMT, int BN, int BK, int LDW, int NT, int UPT, bool FAST = false>
inline void store(threadgroup T* ws, thread const wunit_t<FMT>* u, uint tid) {
    constexpr int UPR = BK / unit_values<FMT>();
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < UPT; j++) {
        const int q = int(tid) + j * NT;
        if (BN * UPR % NT != 0 && q >= BN * UPR) break;
        const int row = q / UPR;
        const int c = q % UPR;
        threadgroup uint4* dst = (threadgroup uint4*)(ws + row * LDW + c * unit_values<FMT>());
        store_one<T, FMT, FAST>(dst, dst + 1, u[j]);
    }
}

// Wide 32-value NVFP4 unit: one coalesced 128-bit uint4 (32 weights) + one 16-bit ushort (2 scales).
struct wunit32_t { uint4 d; ushort s; };

template <typename T, bool SWIZ, bool FAST = false>
inline void store32_off(threadgroup T* ws, int off, thread const wunit32_t& u) {
    const uint sb2 = uint(u.s & 0xFFu) | (uint(u.s >> 8) << 16);
    const uint sh2 = ((sb2 & 0x007F007Fu) << 7) | ((sb2 & 0x00800080u) << 8);
    const float2 s14 = float2(as_type<half2>(sh2)) * 4194304.0f;
    if constexpr (SWIZ) {
        threadgroup uint4* ws_u4 = (threadgroup uint4*)ws;
        ws_u4[off]     = dequant8_nvfp4_sel<FAST>(u.d.x, s14.x);
        ws_u4[off ^ 1] = dequant8_nvfp4_sel<FAST>(u.d.y, s14.x);
        ws_u4[off ^ 2] = dequant8_nvfp4_sel<FAST>(u.d.z, s14.y);
        ws_u4[off ^ 3] = dequant8_nvfp4_sel<FAST>(u.d.w, s14.y);
    } else {
        threadgroup uint4* dst = (threadgroup uint4*)(ws + off);
        dst[0] = dequant8_nvfp4_sel<FAST>(u.d.x, s14.x);
        dst[1] = dequant8_nvfp4_sel<FAST>(u.d.y, s14.x);
        dst[2] = dequant8_nvfp4_sel<FAST>(u.d.z, s14.y);
        dst[3] = dequant8_nvfp4_sel<FAST>(u.d.w, s14.y);
    }
}

// store32_off split in two for EARLY_DEQ: the same four words into registers, then the same
// threadgroup slots.
template <bool FAST>
inline void dequant32_regs(thread const wunit32_t& u, thread uint4* o) {
    const uint sb2 = uint(u.s & 0xFFu) | (uint(u.s >> 8) << 16);
    const uint sh2 = ((sb2 & 0x007F007Fu) << 7) | ((sb2 & 0x00800080u) << 8);
    const float2 s14 = float2(as_type<half2>(sh2)) * 4194304.0f;
    o[0] = dequant8_nvfp4_sel<FAST>(u.d.x, s14.x);
    o[1] = dequant8_nvfp4_sel<FAST>(u.d.y, s14.x);
    o[2] = dequant8_nvfp4_sel<FAST>(u.d.z, s14.y);
    o[3] = dequant8_nvfp4_sel<FAST>(u.d.w, s14.y);
}

template <typename T, bool SWIZ>
inline void store32_regs(threadgroup T* ws, int off, thread const uint4* o) {
    if constexpr (SWIZ) {
        threadgroup uint4* ws_u4 = (threadgroup uint4*)ws;
        ws_u4[off]     = o[0];
        ws_u4[off ^ 1] = o[1];
        ws_u4[off ^ 2] = o[2];
        ws_u4[off ^ 3] = o[3];
    } else {
        threadgroup uint4* dst = (threadgroup uint4*)(ws + off);
        dst[0] = o[0];
        dst[1] = o[1];
        dst[2] = o[2];
        dst[3] = o[3];
    }
}

template <int BN, int BK, int NT, int N, int K, int WPT>
inline void fetch32_at(
    thread wunit32_t* u, const device uchar* w, const device uchar* sc,
    int expert, int n0, int kb, uint tid) {
    constexpr int WPR = BK / 32;
    const int k0 = kb * BK;
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < WPT; j++) {
        const int q = int(tid) + j * NT;
        if ((BN * WPR) % NT != 0 && q >= BN * WPR) break;
        const int row = q / WPR;
        const int c = q % WPR;
        const size_t grow = size_t(expert) * N + size_t(n0 + row);
        u[j].d = *(const device uint4*)(w + grow * size_t(K / 2) + size_t(k0 / 2 + c * 16));
        u[j].s = *(const device ushort*)(sc + grow * size_t(K / 16) + size_t(k0 / 16 + c * 2));
    }
}

template <typename T, int BN, int BK, int LDW, int NT, int WPT, bool SWIZ, bool FAST = false>
inline void store32(threadgroup T* ws, thread const wunit32_t* u, uint tid) {
    constexpr int WPR = BK / 32;
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < WPT; j++) {
        const int q = int(tid) + j * NT;
        if ((BN * WPR) % NT != 0 && q >= BN * WPR) break;
        const int row = q / WPR;
        const int c = q % WPR;
        if constexpr (SWIZ) {
            const int sw = ((row & 3) << 1) | ((row >> 2) & 1);
            store32_off<T, true, FAST>(ws, row * (BK / 8) + ((c * 4) ^ sw), u[j]);
        } else {
            store32_off<T, false, FAST>(ws, row * LDW + c * 32, u[j]);
        }
    }
}

template <typename T, int FMT, int BN, int BK, int NT, int UPT, bool FAST = false>
inline void store_swiz(threadgroup T* ws, thread const wunit_t<FMT>* u, uint tid) {
    constexpr int UPR = BK / unit_values<FMT>();
    threadgroup uint4* ws_u4 = (threadgroup uint4*)ws;
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < UPT; j++) {
        const int q = int(tid) + j * NT;
        if ((BN * UPR) % NT != 0 && q >= BN * UPR) break;
        const int row = q / UPR;
        const int c = q % UPR;
        const int sw = ((row & 3) << 1) | ((row >> 2) & 1);
        const int rBase = row * (BK / 8);
        if constexpr (FMT == 0) {
            store_one<T, 0>(ws_u4 + rBase + (c ^ sw), ws_u4 + rBase + (c ^ sw), u[j]);
        } else {
            const int c0 = c * 2;
            store_one<T, FMT, FAST>(ws_u4 + rBase + (c0 ^ sw), ws_u4 + rBase + ((c0 ^ sw) ^ 1), u[j]);
        }
    }
}
}  // namespace moe

"""#

    // MARK: - Register-to-NAX cap64 1-Dispatch MoE Prefill (NVFP4-sc5 & MXFP8-UE3 + HW FP8)

    enum GateUpTraversal: Int, Sendable {
        case columnsFirst, tilesFirst, bands16, colBand2, colBand3, colBand6, colBand9

        var colBand: Int {
            switch self {
            case .colBand2: return 2
            case .colBand3: return 3
            case .colBand6: return 6
            case .colBand9: return 9
            default: return 0
            }
        }

        static func fromEnv(_ v: Int) -> GateUpTraversal? {
            switch v {
            case 0: return .columnsFirst
            case 1: return .tilesFirst
            case 2: return .colBand2
            case 3: return .colBand3
            case 6: return .colBand6
            case 9: return .colBand9
            default: return nil
            }
        }
    }

    final class RegNaxBank: @unchecked Sendable {
        let format: Inkling2ExpertFormat
        let experts: Int
        let outputs: Int
        let inputs: Int
        let isW13: Bool
        let chunks: MLXArray
        let allFit: Bool
        let rankLut: MLXArray?
        let directRank: Bool
        let bitrev: Bool
        let gateUpTraversal: GateUpTraversal?
        let downTraversal: GateUpTraversal?
        let wideScales: MLXArray?
        let gsWithHint: MLXArray?
        let mxHint: MLXArray?
        let wideSplit: Bool

        init(
            format: Inkling2ExpertFormat, experts: Int, outputs: Int, inputs: Int,
            isW13: Bool, chunks: MLXArray, allFit: Bool,
            rankLut: MLXArray? = nil, directRank: Bool = false, bitrev: Bool = false,
            gateUpTraversal: GateUpTraversal? = nil, downTraversal: GateUpTraversal? = nil,
            wideScales: MLXArray? = nil, gsWithHint: MLXArray? = nil, mxHint: MLXArray? = nil,
            wideSplit: Bool = false
        ) {
            self.format = format
            self.experts = experts
            self.outputs = outputs
            self.inputs = inputs
            self.isW13 = isW13
            self.chunks = chunks
            self.allFit = allFit
            self.rankLut = rankLut
            self.directRank = directRank
            self.bitrev = bitrev
            self.gateUpTraversal = gateUpTraversal
            self.downTraversal = downTraversal
            self.wideScales = wideScales
            self.gsWithHint = gsWithHint
            self.mxHint = mxHint
            self.wideSplit = wideSplit
        }

        func updating(
            gateUpTraversal: GateUpTraversal?? = nil,
            downTraversal: GateUpTraversal?? = nil,
            wideScales: MLXArray?? = nil,
            wideSplit: Bool? = nil
        ) -> RegNaxBank {
            RegNaxBank(
                format: format, experts: experts, outputs: outputs, inputs: inputs,
                isW13: isW13, chunks: chunks, allFit: allFit,
                rankLut: rankLut, directRank: directRank, bitrev: bitrev,
                gateUpTraversal: gateUpTraversal ?? self.gateUpTraversal,
                downTraversal: downTraversal ?? self.downTraversal,
                wideScales: wideScales ?? self.wideScales,
                gsWithHint: gsWithHint,
                mxHint: mxHint,
                wideSplit: wideSplit ?? self.wideSplit)
        }
    }

    private static let regNaxLock = NSLock()
    nonisolated(unsafe) private static var regNaxBanks: [ObjectIdentifier: (MLXArray, RegNaxBank?)] = [:]

    static func regNaxLookup(_ weight: MLXArray) -> RegNaxBank? {
        guard regNaxEnabled else { return nil }
        return regNaxLock.withLock { regNaxBanks[ObjectIdentifier(weight)]?.1 }
    }

    @discardableResult
    static func warmRegNaxBank(_ bank: Inkling2QuantizedExpertBank, isW13: Bool) -> RegNaxBank? {
        guard active, regNaxEnabled else { return nil }
        let id = ObjectIdentifier(bank.weight)
        if let hit = regNaxLock.withLock({ regNaxBanks[id] }) { return hit.1 }
        let built = encodeAndVerifyRegNax(bank, isW13: isW13)
        regNaxLock.withLock { if regNaxBanks[id] == nil { regNaxBanks[id] = (bank.weight, built) } }
        return built
    }

    /// Load-time GPU packing (mandatory 0-bit-error round-trip check) + PSO pre-warming.
    static func warm(_ model: Inkling2Model) {
        guard active, regNaxEnabled else { return }
        typealias Sample = (up: (Bank, RegNaxBank), dn: (Bank, RegNaxBank), gCap: Float, uCap: Float, topK: Int)
        var nvVariants = Set<Int>(), mxVariants = Set<Int>()
        var sampleNV: Sample?, sampleMX: Sample?
        for layer in model.model.layers {
            let mlp = layer.mlp
            guard let qUp = mlp.experts.gateUp as? Inkling2QuantizedExpertBank,
                let qDn = mlp.experts.down as? Inkling2QuantizedExpertBank,
                let bUp = Bank(qUp), let bDn = Bank(qDn),
                let pUp = warmRegNaxBank(qUp, isW13: true),
                let pDn = warmRegNaxBank(qDn, isW13: false)
            else { continue }
            if qUp.format == .nvfp4 {
                nvVariants.insert(
                    (pUp.allFit ? 1 : 0) | (pUp.rankLut != nil ? 2 : 0) | (pUp.directRank ? 4 : 0)
                    | ((!pUp.allFit && pUp.gsWithHint != nil && pfCleanTile) ? 8 : 0))
                nvVariants.insert(
                    (pDn.allFit ? 1 : 0) | (pDn.rankLut != nil ? 2 : 0) | (pDn.directRank ? 4 : 0)
                    | ((!pDn.allFit && pDn.gsWithHint != nil && pfCleanTile) ? 8 : 0))
                if sampleNV == nil
                    || (pfCleanTile && (sampleNV!.up.1.gsWithHint == nil || sampleNV!.dn.1.gsWithHint == nil)
                        && pUp.gsWithHint != nil && pDn.gsWithHint != nil)
                {
                    sampleNV = ((bUp, pUp), (bDn, pDn), mlp.gateSoftcap, mlp.upSoftcap, mlp.router.topK)
                }
            } else if qUp.format == .mxfp8 {
                mxVariants.insert(pUp.allFit ? 1 : 0)
                mxVariants.insert(pDn.allFit ? 1 : 0)
                if sampleMX == nil { sampleMX = ((bUp, pUp), (bDn, pDn), mlp.gateSoftcap, mlp.upSoftcap, mlp.router.topK) }
            }
        }
        let adaptMode = regNaxAdaptMode
        func warmSample(_ s: Sample, variants: Set<Int>) {
            let actTable = constants.activationFactors(s.gCap, s.uCap)
            let capsRaw = constants.caps(s.gCap, s.uCap)
            let dummyX = MLXArray.zeros([1, s.up.0.inputs], dtype: .bfloat16)
            let dummyIdx = MLXArray(Array(0 ..< UInt32(s.topK)), [s.topK])
            let pl = planKernel(
                [dummyIdx], template: [("E", s.up.0.experts), ("BM", 64), ("ADAPT", adaptMode)],
                grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
                outputShapes: [[s.topK * 4], [s.topK], [s.topK]],
                outputDTypes: [.int32, .int32, .int32])
            if Inkling2PrefillOpt.moePlanPar == 1, s.up.0.experts <= 128, s.up.0.experts % 32 == 0, s.topK % 4 == 0 {
                let pf = runPlan(
                    flatIndices: dummyIdx, rows: 1, pairs: s.topK, experts: s.up.0.experts,
                    topK: s.topK, bm: 64, adaptMode: adaptMode, maximumTiles: s.topK, routerHist: nil)
                eval(pf[0])
            } else if Inkling2PrefillOpt.moePlanPar == 2, s.up.0.experts >= 32, s.up.0.experts <= 256, s.up.0.experts % 32 == 0 {
                let dBc = MLXArray.zeros([1, s.up.0.experts], dtype: .uint8)
                let dLr = MLXArray.zeros([1, s.topK], dtype: .uint8)
                let pp = runPlan(
                    flatIndices: dummyIdx, rows: 1, pairs: s.topK, experts: s.up.0.experts,
                    topK: s.topK, bm: 64, adaptMode: adaptMode, maximumTiles: s.topK,
                    routerHist: (dBc, dLr))
                eval(pp[0])
            }
            let upGatherBK = gatherRegBK(for: s.up.0)
            let dnSpec = downBKSpec(for: s.dn.0)
            let upIn = upGatherBK > 0 ? dummyX : runGatherX(dummyX, order: pl[1], pairs: s.topK, topK: s.topK)
            let mid = MLXArray.zeros([s.topK + (s.topK < 32 ? 32 : 0), s.dn.0.inputs], dtype: .bfloat16)
            eval(upIn, pl[1])
            for v in variants {
                let af = (v & 1) != 0
                let rc = (v & 2) != 0
                let dr = (v & 4) != 0
                let ch = (v & 8) != 0
                for useTbl in [true, false] {
                    eval(runRegNaxOne(
                        upIn, tiles: pl[0], order: pl[1], bank: s.up.0, pack: s.up.1, topK: s.topK,
                        pairs: s.topK, maxTiles: s.topK, up: true, table: useTbl,
                        gatherBK: upGatherBK, useACT: upGatherBK > 0,
                        allFitOverride: af, rankCBOverride: rc, directRankOverride: dr,
                        cleanHintOverride: ch, caps: useTbl ? actTable : capsRaw))
                }
                eval(runRegNaxOne(
                    mid, tiles: pl[0], order: pl[1], bank: s.dn.0, pack: s.dn.1, topK: s.topK,
                    pairs: s.topK, maxTiles: s.topK, up: false, table: false,
                    gatherBK: dnSpec.bk, useACT: dnSpec.useACT,
                    allFitOverride: af, rankCBOverride: rc, directRankOverride: dr,
                    cleanHintOverride: ch, caps: capsRaw))
            }
        }
        if let s = sampleNV { warmSample(s, variants: nvVariants) }
        if let s = sampleMX { warmSample(s, variants: mxVariants) }
        prepareGateUpGrid(model)
        let (nvDnSel, mxDnSel) = prepareDownGrid(model)
        func warmDownTraversal(_ s: Sample, variants: Set<Int>, traversal: GateUpTraversal?) {
            guard let traversal, traversal != .columnsFirst else { return }
            let capsRaw = constants.caps(s.gCap, s.uCap)
            let dummyIdx = MLXArray(Array(0 ..< UInt32(s.topK)), [s.topK])
            let pl = planKernel(
                [dummyIdx], template: [("E", s.up.0.experts), ("BM", 64), ("ADAPT", adaptMode)],
                grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
                outputShapes: [[s.topK * 4], [s.topK], [s.topK]],
                outputDTypes: [.int32, .int32, .int32])
            let dnSpec = downBKSpec(for: s.dn.0)
            let mid = MLXArray.zeros([s.topK + (s.topK < 32 ? 32 : 0), s.dn.0.inputs], dtype: .bfloat16)
            eval(mid, pl[0], pl[1])
            for v in variants {
                let af = (v & 1) != 0, rc = (v & 2) != 0, dr = (v & 4) != 0, ch = (v & 8) != 0
                eval(runRegNaxOne(
                    mid, tiles: pl[0], order: pl[1], bank: s.dn.0, pack: s.dn.1, topK: s.topK,
                    pairs: s.topK, maxTiles: s.topK, up: false, table: false,
                    gatherBK: dnSpec.bk, useACT: dnSpec.useACT,
                    allFitOverride: af, rankCBOverride: rc, directRankOverride: dr,
                    cleanHintOverride: ch, traversalOverride: traversal, caps: capsRaw))
            }
        }
        if let s = sampleNV {
            warmDownTraversal(s, variants: nvVariants, traversal: GateUpTraversal.fromEnv(Inkling2PrefillOpt.preDnColBandNV) ?? nvDnSel)
        }
        if let s = sampleMX {
            warmDownTraversal(s, variants: mxVariants, traversal: GateUpTraversal.fromEnv(Inkling2PrefillOpt.preDnColBandMX) ?? mxDnSel)
        }
        prepareStrips(model)
        Memory.clearCache()
        ensureWiredResidency()
    }

    private static let gateUpGridLock = NSLock()
    /// Boot-time prefill gate/up grid traversal tune (ported from submission `e426eca7`):
    /// `columnsFirst` / `tilesFirst` / `bands16` / `colBand2` visit the same (tile, column-block) items in a
    /// different dispatch order. An alternative is kept only if it is bit-identical (`uint16`) to the
    /// baseline on two synthetic 24x/40x-occupancy plans and >= 4% faster (median of 8 ABBA pairs).
    /// `DARKBLOOM_INKLING2_PF_UP_TRAVERSAL_TUNE=0` (or legacy `INK2_PREFILL_TUNE_GRID=0`) disables.
    private static let tuneGateUpGrid = ProcessInfo.processInfo.environment["INK2_PREFILL_TUNE_GRID"] != "0"
        && ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PF_UP_TRAVERSAL_TUNE"] != "0"
        && ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_UP_GRIDXY"] == nil

    private struct GridSample {
        let x, tiles, order: MLXArray
        let pairs, maximumTiles: Int
    }

    private static func gridSample(rows: Int, k: Int, experts: Int, topK: Int, seed: Int) -> GridSample {
        let pairs = rows * topK
        let maxTiles = pairs / 32 + min(experts, pairs)
        var state = UInt32(seed)
        func draw(_ bound: Int) -> Int {
            state = state &* 1664525 &+ 1013904223
            return Int((UInt64(state) * UInt64(bound)) >> 32)
        }
        var ids = [UInt32]()
        ids.reserveCapacity(pairs)
        for _ in 0 ..< rows {
            var selected = Set<Int>()
            while selected.count < topK {
                let hot = draw(4) < 2
                let e = (draw(hot ? experts / 4 : experts) + seed) % experts
                if selected.insert(e).inserted { ids.append(UInt32(e)) }
            }
        }
        let x = MLXRandom.normal([rows, k], key: MLXRandom.key(UInt64(seed))).asType(.bfloat16)
        let plan = runPlan(flatIndices: MLXArray(ids), rows: rows, pairs: pairs,
            experts: experts, topK: topK, bm: 64, adaptMode: regNaxAdaptMode,
            maximumTiles: maxTiles, routerHist: nil)
        eval(x, plan[0], plan[1])
        return GridSample(x: x, tiles: plan[0], order: plan[1], pairs: pairs, maximumTiles: maxTiles)
    }

    private static func prepareGateUpGrid(_ model: Inkling2Model) {
        guard tuneGateUpGrid, regNaxUsesAdapt, regNaxAdaptMode > 0, useActivationFactors,
            (Inkling2PrefillOpt.moePrefillOpt & 32) == 0, Device.defaultDevice().deviceType == .gpu
        else { return }
        gateUpGridLock.withLock {
            var samples = [GridSample]()
            for layer in model.model.layers {
                let mlp = layer.mlp
                guard let q = mlp.experts.gateUp as? Inkling2QuantizedExpertBank, q.format == .nvfp4,
                    let bank = Bank(q), bank.inputs == 2304, bank.outputs == 2304, bank.experts == 128,
                    mlp.router.topK == 8, gatherRegBK(for: bank) == 16,
                    let pack = regNaxLookup(q.weight), pack.isW13, pack.gateUpTraversal == nil,
                    mlp.gateSoftcap > 0, mlp.gateSoftcap.isFinite, mlp.upSoftcap > 0, mlp.upSoftcap.isFinite
                else { continue }
                if samples.isEmpty {
                    samples = [(24, 31), (40, 73)].map { occupancy, seed in
                        gridSample(rows: occupancy * bank.experts / mlp.router.topK,
                            k: bank.inputs, experts: bank.experts, topK: mlp.router.topK, seed: seed)
                    }
                }
                let caps = constants.activationFactors(mlp.gateSoftcap, mlp.upSoftcap)
                let baseline: GateUpTraversal = regNaxConfig(up: true).gridXY ? .columnsFirst : .tilesFirst
                let opposite: GateUpTraversal = baseline == .columnsFirst ? .tilesFirst : .columnsFirst
                // Keep a two-column weight band hot across adjacent expert tiles.
                // Only try this ordering if neither existing alternative qualified.
                let selected = [opposite, .bands16, .colBand2].first { other in
                    samples.allSatisfy { sample in
                        prefersAlternateGrid(sample: sample, bank: bank, pack: pack, caps: caps,
                            baseline: baseline, other: other)
                    }
                } ?? baseline
                let tuned = pack.updating(gateUpTraversal: .some(selected))
                regNaxLock.withLock {
                    let id = ObjectIdentifier(q.weight)
                    if let entry = regNaxBanks[id], entry.0 === q.weight, entry.1 === pack {
                        regNaxBanks[id] = (q.weight, tuned)
                    }
                }
            }
        }
    }

    private static func prefersAlternateGrid(
        sample: GridSample, bank: Bank, pack: RegNaxBank, caps: MLXArray, baseline: GateUpTraversal, other: GateUpTraversal
    ) -> Bool {
        func project(_ traversal: GateUpTraversal) -> MLXArray {
            runRegNaxOne(sample.x, tiles: sample.tiles, order: sample.order, bank: bank, pack: pack,
                topK: 8, pairs: sample.pairs, maxTiles: sample.maximumTiles, up: true, table: true,
                gatherBK: 16, useACT: true, traversalOverride: traversal, caps: caps)
        }
        let original = project(baseline), trial = project(other)
        eval(original, trial)
        guard original.shape == [sample.pairs, bank.outputs / 2], trial.shape == original.shape,
            all(isFinite(original)).item(Bool.self),
            all(original.view(dtype: .uint16) .== trial.view(dtype: .uint16)).item(Bool.self)
        else { return false }
        func elapsed(_ traversal: GateUpTraversal) -> Double {
            let start = DispatchTime.now().uptimeNanoseconds
            eval(project(traversal))
            return Double(DispatchTime.now().uptimeNanoseconds - start)
        }
        var ratios = [Double]()
        for i in 0 ..< 8 {
            let first = i.isMultiple(of: 2) ? baseline : other
            let a = elapsed(first), b = elapsed(first == baseline ? other : baseline)
            guard a > 0, b > 0 else { return false }
            ratios.append(first == baseline ? b / a : a / b)
        }
        ratios.sort()
        return ratios[5] < 1 && (ratios[3] + ratios[4]) * 0.5 <= 0.96
    }

    private struct DownGridSample {
        let tiles, order: MLXArray
        let pairs, maximumTiles: Int
    }

    private static func downGridSample(rows: Int, experts: Int, topK: Int, skewed: Bool, seed: Int) -> DownGridSample {
        let pairs = rows * topK
        let maxTiles = pairs / 32 + min(experts, pairs)
        var state = UInt32(seed)
        func draw(_ bound: Int) -> Int {
            state = state &* 1664525 &+ 1013904223
            return Int((UInt64(state) * UInt64(bound)) >> 32)
        }
        var ids = [UInt32]()
        ids.reserveCapacity(pairs)
        for _ in 0 ..< rows {
            var selected = Set<Int>()
            while selected.count < topK {
                let e: Int
                if skewed {
                    let hot = draw(4) < 2
                    e = (draw(hot ? experts / 4 : experts) + seed) % experts
                } else {
                    e = draw(experts)
                }
                if selected.insert(e).inserted { ids.append(UInt32(e)) }
            }
        }
        let plan = runPlan(flatIndices: MLXArray(ids), rows: rows, pairs: pairs,
            experts: experts, topK: topK, bm: 64, adaptMode: regNaxAdaptMode,
            maximumTiles: maxTiles, routerHist: nil)
        eval(plan[0], plan[1])
        return DownGridSample(tiles: plan[0], order: plan[1], pairs: pairs, maximumTiles: maxTiles)
    }

    /// Boot-time column-band traversal tune for NVFP4 & MXFP8 `DOWN` (`0-ULP` bit-exact permutation of
    /// `(item0, xblk)` threadgroups: groups `COL_BAND` column-blocks across `tilesFirst` so concurrent tiles
    /// share `x` in L2 while spreading DRAM banks and matching 40-core wave multiples).
    private static func prepareDownGrid(_ model: Inkling2Model) -> (GateUpTraversal?, GateUpTraversal?) {
        guard Inkling2PrefillOpt.preDnTune, regNaxUsesAdapt, regNaxAdaptMode > 0,
            ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_DOWN_GRIDXY"] == nil,
            Device.defaultDevice().deviceType == .gpu
        else { return (nil, nil) }

        return gateUpGridLock.withLock {
            let baseline: GateUpTraversal = regNaxConfig(up: false).gridXY ? .columnsFirst : .tilesFirst
            var nvRep: (Bank, RegNaxBank, MLXArray)?
            var mxRep: (Bank, RegNaxBank, MLXArray)?
            for layer in model.model.layers {
                let mlp = layer.mlp
                guard let q = mlp.experts.down as? Inkling2QuantizedExpertBank,
                    let bank = Bank(q), bank.inputs == 1152, bank.outputs == 2304, bank.experts == 128,
                    mlp.router.topK == 8, let pack = regNaxLookup(q.weight), !pack.isW13
                else { continue }
                let caps = constants.caps(mlp.gateSoftcap, mlp.upSoftcap)
                if q.format == .nvfp4, nvRep == nil, Inkling2PrefillOpt.preDnColBandNV < 0 {
                    nvRep = (bank, pack, caps)
                } else if q.format == .mxfp8, mxRep == nil, Inkling2PrefillOpt.preDnColBandMX < 0 {
                    mxRep = (bank, pack, caps)
                }
                if nvRep != nil && mxRep != nil { break }
            }
            guard nvRep != nil || mxRep != nil else { return (nil, nil) }

            let pairs = 512 * 8
            let xDn = MLXRandom.normal([pairs + 64, 1152], key: MLXRandom.key(73)).asType(.bfloat16)
            let samples = [
                downGridSample(rows: 512, experts: 128, topK: 8, skewed: true, seed: 31),
                downGridSample(rows: 512, experts: 128, topK: 8, skewed: false, seed: 79),
            ]
            eval(xDn)

            func tuneOne(
                _ rep: (Bank, RegNaxBank, MLXArray), candidates: [GateUpTraversal], tag: String
            ) -> GateUpTraversal {
                let (bank, pack, caps) = rep
                let dnSpec = downBKSpec(for: bank)
                func project(_ sample: DownGridSample, _ traversal: GateUpTraversal) -> MLXArray {
                    runRegNaxOne(xDn, tiles: sample.tiles, order: sample.order, bank: bank, pack: pack,
                        topK: 8, pairs: sample.pairs, maxTiles: sample.maximumTiles, up: false, table: false,
                        gatherBK: dnSpec.bk, useACT: dnSpec.useACT, traversalOverride: traversal, caps: caps)
                }
                var best = baseline
                var bestScore = 1.0
                // Lock GPU clock before timing candidate 0 so early candidates see P0 frequency.
                for _ in 0 ..< 3 { eval(project(samples[0], baseline)) }
                for cand in candidates where cand != baseline {
                    var sumMed = 0.0
                    var allGood = true
                    for sample in samples {
                        let orig = project(sample, baseline), trial = project(sample, cand)
                        eval(orig, trial)
                        guard orig.shape == [sample.pairs, bank.outputs], trial.shape == orig.shape,
                            all(isFinite(orig)).item(Bool.self),
                            all(orig.view(dtype: .uint16) .== trial.view(dtype: .uint16)).item(Bool.self)
                        else { allGood = false; break }
                        func elapsed(_ tr: GateUpTraversal) -> Double {
                            let outs = (0 ..< 3).map { _ in project(sample, tr) }
                            let t0 = DispatchTime.now().uptimeNanoseconds
                            eval(outs)
                            return Double(DispatchTime.now().uptimeNanoseconds - t0)
                        }
                        var ratios = [Double]()
                        for i in 0 ..< 8 {
                            let first = i.isMultiple(of: 2) ? baseline : cand
                            let a = elapsed(first), b = elapsed(first == baseline ? cand : baseline)
                            guard a > 0, b > 0 else { allGood = false; break }
                            ratios.append(first == baseline ? b / a : a / b)
                        }
                        guard allGood, ratios.count == 8 else { allGood = false; break }
                        ratios.sort()
                        let med = (ratios[3] + ratios[4]) * 0.5
                        if Inkling2PrefillOpt.preDnTuneLog {
                            fputs("[moe-dn-tune] \(tag) cand=\(cand) med=\(String(format: "%.4f", med)) p75=\(String(format: "%.4f", ratios[5]))\n", stderr)
                        }
                        guard ratios[5] < 1.0 && med <= 0.985 else { allGood = false; break }
                        sumMed += med
                    }
                    if allGood {
                        let avg = sumMed / Double(samples.count)
                        if avg < bestScore {
                            bestScore = avg
                            best = cand
                        }
                    }
                }
                Memory.clearCache()
                if Inkling2PrefillOpt.preDnTuneLog {
                    fputs("[moe-dn-tune] \(tag) selected=\(best) avgMed=\(String(format: "%.4f", bestScore))\n", stderr)
                }
                return best
            }

            let nvSel = nvRep.map { tuneOne($0, candidates: [.colBand3, .colBand6, .colBand2, .colBand9, .tilesFirst], tag: "nvfp4") }
            let mxSel = mxRep.map { tuneOne($0, candidates: [.colBand3, .colBand2, .colBand6, .colBand9, .tilesFirst], tag: "mxfp8") }

            for layer in model.model.layers {
                guard let q = layer.mlp.experts.down as? Inkling2QuantizedExpertBank,
                    let bank = Bank(q), bank.inputs == 1152, bank.outputs == 2304, bank.experts == 128,
                    layer.mlp.router.topK == 8, let pack = regNaxLookup(q.weight), !pack.isW13
                else { continue }
                let sel = (q.format == .nvfp4) ? nvSel : ((q.format == .mxfp8) ? mxSel : nil)
                guard let sel else { continue }
                let tuned = pack.updating(downTraversal: .some(sel))
                regNaxLock.withLock {
                    let id = ObjectIdentifier(q.weight)
                    if let entry = regNaxBanks[id], entry.0 === q.weight, entry.1 === pack {
                        regNaxBanks[id] = (q.weight, tuned)
                    }
                }
            }
            return (nvSel, mxSel)
        }
    }

    // Keep the 416-vector bit-reversed weight packets. Transpose only the
    // original E4M3 bytes into the lane order used by the 32-column reader.
    // Verify every byte after the word view and inverse layout transform.
    private static func makeWideScales(_ bank: Bank, up: Bool) -> MLXArray? {
        let d = bank.inputs / 16
        guard let raw = bank.scales, raw.dtype == .uint8,
            raw.shape == [128, 2304, d] else { return nil }
        let bytes: MLXArray
        if up {
            bytes = raw.reshaped(128, 72, 2, 8, 2, d).transposed(0, 1, 5, 3, 4, 2)
        } else {
            bytes = raw.reshaped(128, 72, 4, 8, d).transposed(0, 1, 4, 3, 2)
        }
        let words = bytes.contiguous().reshaped(128, 72, d, 32).view(dtype: .uint32)
        guard words.shape == [128, 72, d, 8] else { return nil }
        let stored = words.view(dtype: .uint8)
        let restored: MLXArray
        if up {
            restored = stored.reshaped(128, 72, d, 8, 2, 2).transposed(0, 1, 5, 3, 4, 2)
        } else {
            restored = stored.reshaped(128, 72, d, 8, 4).transposed(0, 1, 4, 3, 2)
        }
        let same = all(restored.reshaped(128, 2304, d) .== raw)
        eval(words, same)
        return same.item(Bool.self) ? words : nil
    }

    private enum StripMode {
        case regNax, wideV1, wideSplit
    }

    private struct StripLayer {
        let up, down: Bank
        let gu, gd: RegNaxBank
        let caps, factors: MLXArray
        let upScales, downScales: MLXArray?
    }

    private struct StripInput {
        let x, indices, weights: MLXArray
        let rows: Int
    }

    private static func stripInput(
        rows: Int = 0, hot: UInt32 = 0, counts: [Int] = [], seed: UInt64
    ) -> StripInput {
        var ids = [UInt32]()
        if !counts.isEmpty {
            precondition(counts.count <= 16, "stripInput counts exceeds 128 experts")
            for (g, n) in counts.enumerated() {
                for _ in 0 ..< n {
                    for j in 0 ..< 8 { ids.append(UInt32(g * 8 + 7 - j)) }
                }
            }
        } else {
            var state = UInt32(truncatingIfNeeded: seed)
            for _ in 0 ..< rows {
                var selected = Set<UInt32>()
                while selected.count < 8 {
                    state = state &* 1664525 &+ 1013904223
                    // Use a skewed distribution with a few common experts and a long tail.
                    // Permute the ranks before routing. The three workloads vary the tail.
                    let xy = (state >> 24) * (1 + ((state >> 16) & 255))
                    let xyz = xy * (1 + ((state >> 8) & 255))
                    var rank = xyz >> 17
                    if state & 3 == 0 {
                        if hot == 1 { rank = xy >> 9 }
                        if hot == 3 { rank = (xyz * (1 + (state & 255))) >> 25 }
                    }
                    let expert = (rank * 73 + UInt32(truncatingIfNeeded: seed)) & 127
                    if selected.insert(expert).inserted { ids.append(expert) }
                }
            }
        }
        let r = ids.count / 8
        let idx = MLXArray(ids)
        let x = MLXRandom.normal([r, 2304], key: MLXRandom.key(seed)).asType(.bfloat16)
        var weights = [Float]()
        weights.reserveCapacity(ids.count)
        for i in ids.indices {
            let code = (i * 13 + 7) % 31
            weights.append(Float(code + 1) / 128.0)
        }
        let w = MLXArray(weights)
        eval(idx, x, w)
        return StripInput(x: x, indices: idx, weights: w, rows: r)
    }

    // Both arms use the real planner. The reference and trial may assign
    // different positions inside an expert, so compare after inverse routing.
    private static func runStripSample(
        _ input: MLXArray, _ s: StripInput, _ layer: StripLayer, mode: StripMode,
        cleanHintOverride: Bool? = nil
    ) -> (activated: MLXArray, projected: MLXArray, inverse: MLXArray, combined: MLXArray) {
        let p = s.rows * 8
        let a: MLXArray
        let b: MLXArray
        let inv: MLXArray
        switch mode {
        case .wideSplit:
            let narrowCap = max(2, min(128, p))
            let hotCap = max(2, p / 49 + 1)
            let plan = runPlanWideSplit(
                flatIndices: s.indices, rows: s.rows, pairs: p, experts: 128, topK: 8)
            a = runWideStripSplitOne(
                input, narrowTiles: plan[0], hotTiles: plan[1], order: plan[4],
                bank: layer.up, pack: layer.gu, topK: 8, pairs: p,
                narrowCap: narrowCap, hotCap: hotCap, up: true,
                cleanHintOverride: cleanHintOverride, caps: layer.factors)
            b = runWideStripSplitOne(
                a, narrowTiles: plan[2], hotTiles: plan[3], order: plan[4],
                bank: layer.down, pack: layer.gd, topK: 8, pairs: p,
                narrowCap: narrowCap, hotCap: hotCap, up: false,
                cleanHintOverride: cleanHintOverride, caps: layer.caps)
            inv = plan[5]
        case .wideV1:
            let maximum = p / 80 + min(128, p)
            let plan = runPlan(flatIndices: s.indices, rows: s.rows, pairs: p, experts: 128,
                topK: 8, bm: 80, adaptMode: 0, maximumTiles: maximum, routerHist: nil)
            a = runRegNaxOne(input, tiles: plan[0], order: plan[1],
                bank: layer.up, pack: layer.gu, topK: 8, pairs: p, maxTiles: maximum,
                up: true, table: true, gatherBK: 16, useACT: true,
                wideScales: layer.upScales, caps: layer.factors)
            b = runRegNaxOne(a, tiles: plan[0], order: plan[1],
                bank: layer.down, pack: layer.gd, topK: 8, pairs: p, maxTiles: maximum,
                up: false, table: false, gatherBK: 16, useACT: true,
                wideScales: layer.downScales, caps: layer.caps)
            inv = plan[2]
        case .regNax:
            let maximum = p / 32 + min(128, p)
            let plan = runPlan(flatIndices: s.indices, rows: s.rows, pairs: p, experts: 128,
                topK: 8, bm: 64, adaptMode: 3, maximumTiles: maximum, routerHist: nil)
            let upGBK = gatherRegBK(for: layer.up)
            let upIn = upGBK > 0 ? input : runGatherX(input, order: plan[1], pairs: p, topK: 8)
            let dnSpec = downBKSpec(for: layer.down)
            a = runRegNaxOne(upIn, tiles: plan[0], order: plan[1],
                bank: layer.up, pack: layer.gu, topK: 8, pairs: p, maxTiles: maximum,
                up: true, table: true, gatherBK: upGBK, useACT: upGBK > 0,
                cleanHintOverride: cleanHintOverride, caps: layer.factors)
            b = runRegNaxOne(a, tiles: plan[0], order: plan[1],
                bank: layer.down, pack: layer.gd, topK: 8, pairs: p, maxTiles: maximum,
                up: false, table: false, gatherBK: dnSpec.bk, useACT: dnSpec.useACT,
                cleanHintOverride: cleanHintOverride, caps: layer.caps)
            inv = plan[2]
        }
        let y = combineKernel(
            [b, s.indices, inv, s.weights],
            template: [("T", DType.bfloat16), ("N", 2304), ("TOPK", 8), ("SORTED_ASC", false)],
            grid: (288, s.rows, 1), threadGroup: (288, 1, 1),
            outputShapes: [[s.rows, 2304]], outputDTypes: [.bfloat16])[0]
        return (a, b, inv, y)
    }

    private static func checkStrip(
        _ s: StripInput, _ layer: StripLayer, trial: StripMode,
        trialCleanHint: Bool? = nil, base: StripMode = .regNax, baseCleanHint: Bool? = false
    ) -> Bool {
        let a = runStripSample(s.x, s, layer, mode: base, cleanHintOverride: baseCleanHint)
        let b = runStripSample(s.x, s, layer, mode: trial, cleanHintOverride: trialCleanHint)
        func same(_ u: MLXArray, _ v: MLXArray) -> Bool {
            let finite = all(isFinite(u))
            let equal = all(u.view(dtype: .uint16) .== v.view(dtype: .uint16))
            eval(finite, equal)
            return finite.item(Bool.self) && equal.item(Bool.self)
        }
        return same(a.combined, b.combined)
            && same(take(a.activated, a.inverse, axis: 0), take(b.activated, b.inverse, axis: 0))
            && same(take(a.projected, a.inverse, axis: 0), take(b.projected, b.inverse, axis: 0))
    }

    // Use four distinct physical layers per observation. Include grouping,
    // projections and ordinary weighted combination in both dependent chains.
    private static func selectStripsRace(
        _ layers: [StripLayer], samples: [StripInput],
        trial: StripMode, base: StripMode, maxMedian: Double, minWins: Int, tag: String
    ) -> Bool {
        guard layers.count == 4 else { return false }
        var medians = [Double]()
        for s in samples {
            func chain(_ useTrial: Bool) -> MLXArray {
                var x = s.x
                let m = useTrial ? trial : base
                for layer in layers {
                    x = runStripSample(x, s, layer, mode: m).combined
                }
                return x
            }
            let ref = chain(false), alt = chain(true)
            eval(ref, alt)
            let finite = all(isFinite(ref))
            let equal = all(ref.view(dtype: .uint16) .== alt.view(dtype: .uint16))
            eval(finite, equal)
            guard finite.item(Bool.self) && equal.item(Bool.self) else { return false }
            func elapsed(_ useTrial: Bool) -> Double {
                let out = chain(useTrial)
                let start = DispatchTime.now().uptimeNanoseconds
                eval(out)
                return Double(DispatchTime.now().uptimeNanoseconds - start)
            }
            var ratios = [Double]()
            for i in 0 ..< 6 {
                let first = i.isMultiple(of: 2)
                let a = elapsed(first), b = elapsed(!first)
                guard a > 0, b > 0 else { return false }
                ratios.append(first ? a / b : b / a)
            }
            ratios.sort()
            let median = (ratios[2] + ratios[3]) * 0.5
            let winIdx = max(0, min(5, minWins - 1))
            if pfWideSplitLog {
                fputs("[moe-strip-race] \(tag) rows=\(s.rows) med=\(String(format: "%.4f", median)) r[\(winIdx)]=\(String(format: "%.4f", ratios[winIdx]))\n", stderr)
            }
            guard median < 1, ratios[winIdx] < 1 else { return false }
            medians.append(median)
        }
        let ok = medians.count == 3 && medians.sorted()[1] <= maxMedian
        if pfWideSplitLog {
            fputs("[moe-strip-race] \(tag) result=\(ok) medOfMed=\(String(format: "%.4f", medians.count == 3 ? medians.sorted()[1] : 9.9999))\n", stderr)
        }
        return ok
    }

    private struct StripSamples {
        let boundaries, boundariesExtra, boundariesAllHot, boundariesAllNarrow: StripInput
        let tests: [StripInput]
    }

    private static func commitWideSplit(_ items: [StripLayer]) {
        regNaxLock.withLock {
            for b in items {
                let u = ObjectIdentifier(b.up.weight), d = ObjectIdentifier(b.down.weight)
                guard regNaxBanks[u]?.1 === b.gu, regNaxBanks[d]?.1 === b.gd else { continue }
                regNaxBanks[u] = (b.up.weight, b.gu.updating(wideScales: .some(nil), wideSplit: true))
                regNaxBanks[d] = (b.down.weight, b.gd.updating(wideScales: .some(nil), wideSplit: true))
            }
        }
    }

    private static func prepareStrips(_ model: Inkling2Model) {
        #if os(macOS)
        guard #available(macOS 26.2, *), envFlag("DARKBLOOM_INKLING2_PREFILL_WIDE"),
            regNaxActive, useActivationFactors, Device.defaultDevice().deviceType == .gpu,
            regNaxAdaptMode == 3, Inkling2PrefillOpt.moePlanPar == 0,
            (Inkling2PrefillOpt.moePrefillOpt & 32) == 0
        else { return }
        let gpu = GPU.deviceInfo()
        guard gpu.architecture.hasSuffix("17s") else { return }
        let limit = Int(clamping: gpu.maxRecommendedWorkingSetSize)
        let canRunNV = (Inkling2PrefillOpt.moePrefillOpt & 8) == 0
            && Inkling2PrefillOpt.nvNarrowMul && Inkling2PrefillOpt.nvUnpack12Op
            && regNaxUsesBitrev(format: .nvfp4, isW13: true)
            && regNaxUsesBitrev(format: .nvfp4, isW13: false)
            && (pfWideSplit || Memory.activeMemory + (2 << 30) < limit)
        let canRunMX = pfWideSplitMX
        guard canRunNV || canRunMX else { return }
        gateUpGridLock.withLock {
            let samples = StripSamples(
                boundaries: stripInput(counts: [
                    1, 15, 16, 17, 32, 48, 49, 64, 65, 79, 80, 81, 95, 96, 97, 177
                ], seed: 877),
                boundariesExtra: stripInput(counts: [
                    48, 49, 128, 129, 144, 145, 160, 161
                ], seed: 911),
                boundariesAllHot: stripInput(counts: [64, 80], seed: 929),
                boundariesAllNarrow: stripInput(counts: [1, 48], seed: 941),
                tests: [
                    stripInput(rows: 30 * 16, hot: 2, seed: 751),
                    stripInput(rows: 34 * 16, hot: 1, seed: 619),
                    stripInput(rows: 31 * 16, hot: 3, seed: 313),
                ])
            if canRunNV { prepareStripsNV(model, samples: samples, limit: limit) }
            if canRunMX { prepareStripsMX(model, samples: samples) }
        }
        #endif
    }

    private static func prepareStripsNV(_ model: Inkling2Model, samples: StripSamples, limit: Int) {
        let trySplit = pfWideSplit
        let canTryV1 = Memory.activeMemory + (2 << 30) < limit
        guard trySplit || canTryV1 else { return }
        let boundaries = samples.boundaries
        let boundariesExtra = samples.boundariesExtra
        let boundariesAllHot = samples.boundariesAllHot
        let boundariesAllNarrow = samples.boundariesAllNarrow
        let tests = samples.tests
        func checked(_ b: Bank, _ p: RegNaxBank) -> Bool {
            b.stored(dtype: .bfloat16) && b.format == .nvfp4 && p.format == .nvfp4
                && b.experts == 128 && p.experts == 128 && b.outputs == 2304 && p.outputs == 2304
                && b.inputs == p.inputs && p.bitrev && p.rankLut == nil && !p.directRank
                && p.wideScales == nil && !p.wideSplit
                && p.chunks.dtype == .uint32 && p.chunks.shape == [128, 72, b.inputs / 384, 416 * 4]
        }
        func commitV1(_ items: [StripLayer]) {
            regNaxLock.withLock {
                for b in items {
                    let u = ObjectIdentifier(b.up.weight), d = ObjectIdentifier(b.down.weight)
                    guard regNaxBanks[u]?.1 === b.gu, regNaxBanks[d]?.1 === b.gd,
                        b.upScales != nil, b.downScales != nil else { return }
                }
                for b in items {
                    regNaxBanks[ObjectIdentifier(b.up.weight)] = (b.up.weight, b.gu.updating(wideScales: .some(b.upScales), wideSplit: false))
                    regNaxBanks[ObjectIdentifier(b.down.weight)] = (b.down.weight, b.gd.updating(wideScales: .some(b.downScales), wideSplit: false))
                }
            }
        }

        var eligible = [StripLayer]()
        for layer in model.model.layers {
            let m = layer.mlp
            guard m.router.topK == 8, m.gateSoftcap.isFinite, m.gateSoftcap > 0,
                m.upSoftcap.isFinite, m.upSoftcap > 0,
                let up = Bank(m.experts.gateUp), let dn = Bank(m.experts.down),
                up.inputs == 2304, dn.inputs == 1152,
                let gu = regNaxLookup(up.weight), let gd = regNaxLookup(dn.weight),
                gu.isW13, !gd.isW13, checked(up, gu), checked(dn, gd)
            else { continue }
            eligible.append(StripLayer(
                up: up, down: dn, gu: gu, gd: gd,
                caps: constants.caps(m.gateSoftcap, m.upSoftcap),
                factors: constants.activationFactors(m.gateSoftcap, m.upSoftcap),
                upScales: nil, downScales: nil))
        }
        guard eligible.count >= 4 else { return }

        // One-time 0-ULP parity check for Part A (CLEAN_HINT=true vs CLEAN_HINT=false).
        if pfCleanTile, let firstDirty = eligible.first(where: { !$0.gu.allFit || !$0.gd.allFit }) {
            guard checkStrip(boundaries, firstDirty, trial: .regNax, trialCleanHint: true, base: .regNax, baseCleanHint: false)
            else { return }
        }

        var startV1Idx = 0
        if trySplit {
            var batch0 = [StripLayer]()
            var firstChecked = false
            for (idx, item) in eligible.prefix(4).enumerated() {
                let extraOk = firstChecked || (
                    checkStrip(boundariesExtra, item, trial: .wideSplit)
                    && checkStrip(boundariesAllHot, item, trial: .wideSplit)
                    && checkStrip(boundariesAllNarrow, item, trial: .wideSplit))
                guard extraOk,
                    checkStrip(boundaries, item, trial: .wideSplit),
                    checkStrip(tests[idx % 3], item, trial: .wideSplit)
                else { break }
                firstChecked = true
                batch0.append(item)
            }
            if batch0.count == 4 {
                // Build temporary wideScales ONLY on Batch 0 to identify 2a01c6a's true incumbent.
                var batch0V1 = [StripLayer]()
                var v1Won = false
                if canTryV1, Memory.activeMemory + (1 << 30) < limit {
                    for (idx, item) in batch0.enumerated() {
                        guard let us = makeWideScales(item.up, up: true),
                            let ds = makeWideScales(item.down, up: false)
                        else { break }
                        let withScales = StripLayer(
                            up: item.up, down: item.down, gu: item.gu, gd: item.gd,
                            caps: item.caps, factors: item.factors, upScales: us, downScales: ds)
                        guard checkStrip(boundaries, withScales, trial: .wideV1),
                            checkStrip(tests[idx % 3], withScales, trial: .wideV1)
                        else { break }
                        batch0V1.append(withScales)
                    }
                    if batch0V1.count == 4 {
                        v1Won = selectStripsRace(
                            batch0V1, samples: tests, trial: .wideV1, base: .regNax,
                            maxMedian: 0.975, minWins: 4, tag: "v1_vs_regnax")
                    }
                }
                let raceLayers = v1Won ? batch0V1 : batch0
                let incumbent: StripMode = v1Won ? .wideV1 : .regNax
                let splitWon = selectStripsRace(
                    raceLayers, samples: tests, trial: .wideSplit, base: incumbent,
                    maxMedian: 0.985, minWins: 5,
                    tag: v1Won ? "split_vs_v1" : "split_vs_regnax")
                if splitWon {
                    batch0V1.removeAll()
                    Memory.clearCache()
                    var verified = batch0
                    for idx in 4 ..< eligible.count {
                        let item = eligible[idx]
                        if checkStrip(boundaries, item, trial: .wideSplit),
                            checkStrip(tests[idx % 3], item, trial: .wideSplit)
                        {
                            verified.append(item)
                        }
                    }
                    commitWideSplit(verified)
                    return
                } else if v1Won {
                    commitV1(batch0V1)
                    startV1Idx = 4
                } else {
                    startV1Idx = 4
                }
            }
        }

        guard canTryV1 else { return }
        var batch = [StripLayer]()
        for idx in startV1Idx ..< eligible.count {
            guard Memory.activeMemory + (1 << 30) < limit else { break }
            let baseItem = eligible[idx]
            guard let upScales = makeWideScales(baseItem.up, up: true),
                let downScales = makeWideScales(baseItem.down, up: false)
            else { continue }
            let item = StripLayer(
                up: baseItem.up, down: baseItem.down, gu: baseItem.gu, gd: baseItem.gd,
                caps: baseItem.caps, factors: baseItem.factors,
                upScales: upScales, downScales: downScales)
            guard checkStrip(boundaries, item, trial: .wideV1),
                checkStrip(tests[batch.count % 3], item, trial: .wideV1)
            else { continue }
            batch.append(item)
            if batch.count == 4 {
                if selectStripsRace(
                    batch, samples: tests, trial: .wideV1, base: .regNax,
                    maxMedian: 0.975, minWins: 4, tag: "v1_batch")
                {
                    commitV1(batch)
                }
                batch.removeAll(keepingCapacity: true)
            }
        }
    }

    private static func prepareStripsMX(_ model: Inkling2Model, samples: StripSamples) {
        guard pfWideSplitMX else { return }
        func checked(_ b: Bank, _ p: RegNaxBank) -> Bool {
            b.stored(dtype: .bfloat16) && b.format == .mxfp8 && p.format == .mxfp8
                && b.experts == 128 && p.experts == 128 && b.outputs == 2304 && p.outputs == 2304
                && b.inputs == p.inputs && b.inputs % 288 == 0 && !p.wideSplit
                && p.chunks.dtype == .uint32 && p.chunks.shape == [128, 72, b.inputs / 288, 584 * 4]
        }
        var eligible = [StripLayer]()
        for layer in model.model.layers {
            let m = layer.mlp
            guard m.router.topK == 8, m.gateSoftcap.isFinite, m.gateSoftcap > 0,
                m.upSoftcap.isFinite, m.upSoftcap > 0,
                let up = Bank(m.experts.gateUp), let dn = Bank(m.experts.down),
                up.inputs == 2304, dn.inputs == 1152,
                let gu = regNaxLookup(up.weight), let gd = regNaxLookup(dn.weight),
                gu.isW13, !gd.isW13, checked(up, gu), checked(dn, gd)
            else { continue }
            eligible.append(StripLayer(
                up: up, down: dn, gu: gu, gd: gd,
                caps: constants.caps(m.gateSoftcap, m.upSoftcap),
                factors: constants.activationFactors(m.gateSoftcap, m.upSoftcap),
                upScales: nil, downScales: nil))
        }
        guard eligible.count >= 4 else { return }

        var batch0 = [StripLayer]()
        for item in eligible.prefix(4) {
            guard checkStrip(samples.boundaries, item, trial: .wideSplit),
                checkStrip(samples.boundariesExtra, item, trial: .wideSplit),
                checkStrip(samples.boundariesAllHot, item, trial: .wideSplit),
                checkStrip(samples.boundariesAllNarrow, item, trial: .wideSplit),
                checkStrip(samples.tests[0], item, trial: .wideSplit),
                checkStrip(samples.tests[1], item, trial: .wideSplit),
                checkStrip(samples.tests[2], item, trial: .wideSplit)
            else { return }
            batch0.append(item)
        }
        guard batch0.count == 4 else { return }

        let splitWon = selectStripsRace(
            batch0, samples: samples.tests, trial: .wideSplit, base: .regNax,
            maxMedian: 0.985, minWins: 5, tag: "mx_split_vs_regnax")
        guard splitWon else { return }

        var verified = batch0
        for idx in 4 ..< eligible.count {
            let item = eligible[idx]
            if checkStrip(samples.boundaries, item, trial: .wideSplit),
                checkStrip(samples.tests[idx % 3], item, trial: .wideSplit)
            {
                verified.append(item)
            }
        }
        commitWideSplit(verified)
    }

    /// Wires resident model weights + `RegNaxBank` buffers at load time (mirroring `EngineV2`)
    /// so untouched prefill banks do not incur macOS IOGPU re-wire stalls after decode phases.
    private static func ensureWiredResidency() {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        let maxRec = GPU.deviceInfo().maxRecommendedWorkingSetSize
        guard maxRec > 0 else { return }
        let ceiling = UInt64(64) * 1024 * 1024 * 1024
        let fraction = UInt64(Double(maxRec) * 0.80)
        let active = UInt64(max(0, Memory.activeMemory)) + (16 << 20)
        let desired = min(min(ceiling, fraction), active)
        guard desired > 0, desired <= maxRec else { return }
        var previous: size_t = 0
        let status = mlx_set_wired_limit(&previous, size_t(desired))
        if status == 0 && previous > size_t(desired) {
            var ignored: size_t = 0
            _ = mlx_set_wired_limit(&ignored, previous)
        }
    }

    private static func buildRegNaxRankCodebook(_ scales: MLXArray)
        -> (rankMap: MLXArray, lutByte: MLXArray, lutBF16: MLXArray, distinctCount: Int)?
    {
        let totalBytes = scales.size
        guard totalBytes > 0, totalBytes % 16 == 0 else { return nil }
        let totalU4 = totalBytes / 16
        let histPrm = MLXArray([UInt32(totalU4), 0, 0, 0, 0, 0, 0, 0], [8])
        let histGrid = min(65536, ((totalU4 + 255) / 256) * 256)
        let hist = regNaxScaleHistKernel(
            [scales, histPrm],
            grid: (histGrid, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[256]], outputDTypes: [.uint32], initValue: 0)[0]
        eval(hist)
        let counts = hist.asArray(UInt32.self)
        var distinct: [UInt8] = []
        distinct.reserveCapacity(64)
        for b in 0 ..< 256 where counts[b] > 0 { distinct.append(UInt8(b)) }
        guard !distinct.isEmpty, distinct.count <= 64 else { return nil }
        var rankBytes = [UInt8](repeating: 0, count: 256)
        var lutBytes = [UInt8](repeating: 0, count: 64)
        for (r, b) in distinct.enumerated() {
            rankBytes[Int(b)] = UInt8(r)
            lutBytes[r] = b
        }
        let rankMap = MLXArray(rankBytes, [256])
        let lutByte = MLXArray(lutBytes, [64])
        let lutBF16 = regNaxBuildScLutKernel(
            [lutByte], grid: (32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[64]], outputDTypes: [.bfloat16])[0]
        eval(rankMap, lutByte, lutBF16)
        return (rankMap, lutByte, lutBF16, distinct.count)
    }

    private static func encodeAndVerifyRegNax(
        _ bank: Inkling2QuantizedExpertBank, isW13: Bool
    ) -> RegNaxBank? {
        let e = bank.experts, n = bank.outputDimensions, k = bank.inputDimensions
        guard e >= 1, n % 64 == 0, bank.weight.dtype == .uint32, bank.scales.dtype == .uint8 else {
            return nil
        }
        let nTiles = n / 32
        let isMx = bank.format == .mxfp8
        let chunkK = isMx ? 288 : 384
        let chunkU4 = isMx ? 584 : 416
        guard (isMx || bank.format == .nvfp4), k % chunkK == 0,
            bank.weight.shape == [e, n, k / (isMx ? 4 : 8)],
            bank.scales.shape == [e, n, k / (isMx ? 32 : 16)]
        else { return nil }
        let nChunks = k / chunkK
        let gx = ((nChunks + 3) / 4) * 128
        let useBitrev = regNaxUsesBitrev(format: bank.format, isW13: isW13)
        if !isMx, (Inkling2PrefillOpt.moePrefillOpt & 8) != 0,
            let cb = buildRegNaxRankCodebook(bank.scales)
        {
            let direct = cb.distinctCount <= 32
            let prmRank = MLXArray([UInt32(e), UInt32(n), UInt32(k), isW13 ? 1 : 0, direct ? 1 : 0, 0, 0, 0], [8])
            let packed = regNaxPackNVFP4RankKernel(
                [bank.weight, bank.scales, cb.rankMap, prmRank],
                template: [("BITREV", useBitrev)],
                grid: (gx, nTiles, e), threadGroup: (128, 1, 1),
                outputShapes: [[e, nTiles, nChunks, chunkU4 * 4]], outputDTypes: [.uint32])[0]
            let stats = regNaxVerifyNVFP4RankKernel(
                [bank.weight, bank.scales, packed, cb.lutByte, prmRank],
                template: [("BITREV", useBitrev)],
                grid: (gx, nTiles, e), threadGroup: (128, 1, 1),
                outputShapes: [[2]], outputDTypes: [.uint32], initValue: 0)[0]
            eval(packed, stats)
            let st = stats.asArray(UInt32.self)
            if st[0] == 0 {
                return RegNaxBank(
                    format: bank.format, experts: e, outputs: n, inputs: k, isW13: isW13,
                    chunks: packed, allFit: st[1] == 0, rankLut: cb.lutBF16, directRank: direct,
                    bitrev: useBitrev)
            }
        }
        let prm = MLXArray([UInt32(e), UInt32(n), UInt32(k), isW13 ? 1 : 0], [4])
        let hintW = (nTiles + 31) / 32
        let packed = isMx
            ? regNaxPackMXFP8Kernel(
                [bank.weight, bank.scales, prm],
                grid: (gx, nTiles, e), threadGroup: (128, 1, 1),
                outputShapes: [[e, nTiles, nChunks, chunkU4 * 4]], outputDTypes: [.uint32])[0]
            : regNaxPackNVFP4Kernel(
                [bank.weight, bank.scales, prm],
                template: [("BITREV", useBitrev)],
                grid: (gx, nTiles, e), threadGroup: (128, 1, 1),
                outputShapes: [[e, nTiles, nChunks, chunkU4 * 4]], outputDTypes: [.uint32])[0]
        let stats = isMx
            ? regNaxVerifyMXFP8Kernel(
                [bank.weight, bank.scales, packed, prm],
                grid: (gx, nTiles, e), threadGroup: (128, 1, 1),
                outputShapes: [[2 + e * hintW]], outputDTypes: [.uint32], initValue: 0)[0]
            : regNaxVerifyNVFP4Kernel(
                [bank.weight, bank.scales, packed, prm],
                template: [("BITREV", useBitrev)],
                grid: (gx, nTiles, e), threadGroup: (128, 1, 1),
                outputShapes: [[2 + e * hintW]], outputDTypes: [.uint32], initValue: 0)[0]
        eval(packed, stats)
        let st = stats.asArray(UInt32.self)
        guard st[0] == 0 else { return nil }
        var allFit = st[1] == 0
        var gsWithHint: MLXArray? = nil
        var mxHint: MLXArray? = nil
        if st.count == 2 + e * hintW {
            let bitmap = Array(st[2 ..< (2 + e * hintW)])
            let anyDirtyBit = bitmap.contains { $0 != 0 }
            let tailMask: UInt32 = (nTiles & 31) == 0 ? 0 : ~((UInt32(1) << (nTiles & 31)) - 1)
            var cleanTail = true
            if tailMask != 0 {
                for ei in 0 ..< e where (bitmap[ei * hintW + (hintW - 1)] & tailMask) != 0 {
                    cleanTail = false
                    break
                }
            }
            let consistent = cleanTail && (allFit ? !anyDirtyBit : anyDirtyBit)
            if !consistent {
                allFit = false
                gsWithHint = nil
                mxHint = nil
            } else if !isMx {
                if pfCleanTile, e + e * hintW >= 8,
                    let gs = bank.globalScale, gs.dtype == .float32, gs.size == e
                {
                    let gsU32 = gs.reshaped(e).contiguous().view(dtype: .uint32)
                    let hintU32 = MLXArray(bitmap, [e * hintW])
                    let combined = concatenated([gsU32, hintU32], axis: 0).contiguous().view(dtype: .float32)
                    eval(combined)
                    if combined.dtype == .float32 && combined.shape == [e + e * hintW] {
                        gsWithHint = combined
                    }
                }
            } else if !allFit, pfCleanTile, e * hintW >= 8 {
                let hintU32 = MLXArray(bitmap, [e * hintW])
                eval(hintU32)
                if hintU32.dtype == .uint32 && hintU32.shape == [e * hintW] {
                    mxHint = hintU32
                }
            }
        }
        return RegNaxBank(
            format: bank.format, experts: e, outputs: n, inputs: k, isW13: isW13,
            chunks: packed, allFit: allFit, bitrev: useBitrev, gsWithHint: gsWithHint, mxHint: mxHint)
    }

    private static var regNaxUsesAdapt: Bool { regNaxMode == 0 }
    private static var regNaxAdaptMode: Int {
        guard regNaxUsesAdapt else { return 0 }
        let opt = Inkling2PrefillOpt.moePrefillOpt
        if (opt & 4) != 0 { return 3 }
        if (opt & 2) != 0 { return 2 }
        return 1
    }

    private static func regNaxConfig(up: Bool) -> (lmode: Int, sgN: Int, gridXY: Bool) {
        let baseGrid = up ? Inkling2PrefillOpt.moeUpGridXY : Inkling2PrefillOpt.moeDownGridXY
        return regNaxMode == 0 ? (1, 2, baseGrid) : (0, up ? 4 : 2, baseGrid)
    }

    private static func gatherRegBK(forFormat format: Inkling2ExpertFormat) -> Int {
        switch Inkling2PrefillOpt.moeGatherReg {
        case 1: return 32
        case 2: return 16
        case 3: return format == .nvfp4 ? 32 : 0
        case 4: return format == .nvfp4 ? 16 : 0
        default: return 0
        }
    }

    private static func gatherRegBK(for bank: Bank) -> Int {
        gatherRegBK(forFormat: bank.format)
    }

    private static func downBKSpec(forFormat format: Inkling2ExpertFormat) -> (bk: Int, useACT: Bool) {
        switch Inkling2PrefillOpt.moeDownBK {
        case 16: return (16, true)
        case 32: return (32, true)
        case 116: return (16, false)
        case 132: return (32, false)
        case 216: return format == .nvfp4 ? (16, false) : (0, false)
        case 232: return format == .nvfp4 ? (32, false) : (0, false)
        case 316: return format == .nvfp4 ? (16, true) : (0, false)
        default: return (0, false)
        }
    }

    private static func downBKSpec(for bank: Bank) -> (bk: Int, useACT: Bool) {
        downBKSpec(forFormat: bank.format)
    }

    private static func regNaxUsesBitrev(format: Inkling2ExpertFormat, isW13: Bool) -> Bool {
        guard format == .nvfp4, Inkling2PrefillOpt.nvUnpackBitrev else { return false }
        if isW13 {
            return gatherRegBK(forFormat: format) == 16 && (Inkling2PrefillOpt.registerUnpackMask & 1) != 0
        }
        let dn = downBKSpec(forFormat: format)
        return dn.bk == 16 && dn.useACT && (Inkling2PrefillOpt.registerUnpackMask & 2) != 0
    }

    private static func runPlan(
        flatIndices: MLXArray, rows: Int, pairs: Int, experts: Int, topK: Int,
        bm: Int, adaptMode: Int, maximumTiles: Int,
        routerHist: (blkCnt: MLXArray, locRank: MLXArray)?
    ) -> [MLXArray] {
        let parMode = Inkling2PrefillOpt.moePlanPar
        let baseTile = Tile(rows: bm, columns: 64, depth: 64, rowGroups: 4, columnGroups: 2, padding: 16)
        if parMode == 2, let hist = routerHist,
            experts >= 32, experts <= 256, experts % 32 == 0,
            hist.blkCnt.dim(0) == (rows + 15) / 16, hist.blkCnt.dim(1) == experts
        {
            let nb = hist.blkCnt.dim(0)
            let flatRank = hist.locRank.reshaped(pairs)
            return launches.launch(
                Key(kind: 500 + adaptMode, format: nb, n: maximumTiles, k: 0,
                    experts: experts, topK: topK, rows: rows, tile: baseTile)
            ) {
                planParKernel.prepare(
                    template: [("E", experts), ("BM", bm), ("ADAPT", adaptMode), ("TOPK", topK)],
                    grid: (nb * experts, 1, 1), threadGroup: (experts, 1, 1),
                    outputShapes: [[maximumTiles * 4], [pairs], [pairs]],
                    outputDTypes: [.int32, .int32, .int32])
            }([flatIndices, hist.blkCnt, flatRank])
        }
        if parMode >= 1, pairs > 0, pairs % 4 == 0, pairs <= 8192, experts <= 128, experts % 32 == 0 {
            let nsg = 16
            let nt = nsg * 32
            let maxU4 = max(1, (pairs + nt * 4 - 1) / (nt * 4))
            return launches.launch(
                Key(kind: 400 + adaptMode, format: maxU4, n: maximumTiles, k: 0,
                    experts: experts, topK: topK, rows: rows, tile: baseTile)
            ) {
                planFastKernel.prepare(
                    template: [("E", experts), ("BM", bm), ("ADAPT", adaptMode), ("NSG", nsg), ("MAX_U4", maxU4)],
                    grid: (nt, 1, 1), threadGroup: (nt, 1, 1),
                    outputShapes: [[maximumTiles * 4], [pairs], [pairs]],
                    outputDTypes: [.int32, .int32, .int32])
            }([flatIndices])
        }
        return launches.launch(
            Key(kind: adaptMode == 0 ? 0 : (adaptMode == 1 ? 26 : (26 + adaptMode)),
                format: 0, n: 0, k: 0, experts: experts, topK: topK, rows: rows, tile: baseTile)
        ) {
            planKernel.prepare(
                template: [("E", experts), ("BM", bm), ("ADAPT", adaptMode)],
                grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
                outputShapes: [[maximumTiles * 4], [pairs], [pairs]],
                outputDTypes: [.int32, .int32, .int32])
        }([flatIndices])
    }

    private static func runGatherX(_ x: MLXArray, order: MLXArray, pairs: Int, topK: Int) -> MLXArray {
        let k = x.dim(1)
        let outRows = pairs + (pairs < 32 ? 32 : 0)
        let tg = (k % 1152 == 0) ? 144 : 128
        let key = Key(kind: 28, format: tg, n: 0, k: k, experts: 0, topK: topK, rows: pairs, tile: Tile())
        let launch = launches.launch(key) {
            gatherXKernel.prepare(
                template: [("K", k), ("TOPK", topK)],
                grid: (tg, outRows, 1), threadGroup: (tg, 1, 1),
                outputShapes: [[outRows, k]], outputDTypes: [.bfloat16])
        }
        return launch([x, order])[0]
    }

    private static func runRegNaxOne(
        _ input: MLXArray, tiles: MLXArray, order: MLXArray, bank: Bank, pack: RegNaxBank,
        topK: Int, pairs: Int, maxTiles: Int, up: Bool, table: Bool,
        gatherBK: Int = 0, useACT: Bool = false,
        allFitOverride: Bool? = nil, rankCBOverride: Bool? = nil,
        directRankOverride: Bool? = nil, cleanHintOverride: Bool? = nil,
        traversalOverride: GateUpTraversal? = nil,
        wideScales: MLXArray? = nil, caps: MLXArray
    ) -> MLXArray {
        let isMx = bank.format == .mxfp8
        let opt = Inkling2PrefillOpt.moePrefillOpt
        let cfg = regNaxConfig(up: up)
        let tuned = up && !isMx && gatherBK == 16 && useACT && table
            && pairs >= 24 * bank.experts && pairs <= 40 * bank.experts
        let dnEnvOverride = GateUpTraversal.fromEnv(
            isMx ? Inkling2PrefillOpt.preDnColBandMX : Inkling2PrefillOpt.preDnColBandNV)
        let dnTuned = !up && pairs >= 16 * bank.experts
        let traversal = traversalOverride
            ?? (up
                ? (tuned ? pack.gateUpTraversal : nil)
                : (dnTuned ? (dnEnvOverride ?? pack.downTraversal) : nil))
        let colBand = traversal?.colBand ?? 0
        let gridXY = traversal.map { $0 != .tilesFirst && $0.colBand == 0 } ?? cfg.gridXY
        let banded = traversal == .bands16
        let nTiles = bank.outputs / 32
        let effLmode = (cfg.lmode == 1 && nTiles % 4 != 0) ? 0 : cfg.lmode
        let effSgN = (effLmode == 1) ? 2 : ((nTiles % cfg.sgN == 0) ? cfg.sgN : 2)
        let effThreads = 2 * effSgN * 32
        let nGroups = (effLmode == 1) ? (nTiles / 4) : (nTiles / effSgN)
        let allFit = allFitOverride ?? pack.allFit
        let fastDeq = (Inkling2PrefillOpt.regNaxOpt & 1) != 0
        let interleave = (effLmode == 1) && ((opt & 6) != 0)
        let inlineRaw = (opt & 1) != 0
        let rankCB = !isMx && (rankCBOverride ?? (pack.rankLut != nil))
        let directRank = rankCB && (directRankOverride ?? pack.directRank)
        let effGatherBK = (gatherBK == 16 || gatherBK == 32) ? gatherBK : 0
        let effUseACT = effGatherBK > 0 && (up || useACT)
        let rawTight = max(0, min(2, up ? Inkling2PrefillOpt.moeBK16TightUp : Inkling2PrefillOpt.moeBK16Tight))
        let effTight = effGatherBK > 0
            ? ((rawTight == 2 && (effGatherBK != 16 || !effUseACT)) ? 1 : rawTight)
            : 0
        let registerUnpack = !isMx && effGatherBK == 16 && effUseACT
            && (Inkling2PrefillOpt.registerUnpackMask & (up ? 1 : 2)) != 0
        let nvUnpack12Op = !isMx && registerUnpack && Inkling2PrefillOpt.nvUnpack12Op
        let nvUnpackBitrev = !isMx && registerUnpack && pack.bitrev
        let nvNarrowMul = !isMx && registerUnpack && Inkling2PrefillOpt.nvNarrowMul
        let mxBK64 = isMx && effGatherBK == 0 && (opt & 16) != 0 && bank.inputs % 64 == 0 && bank.inputs % 288 == 0
        let nvTilesSel = up ? Inkling2PrefillOpt.preGridTilesNum : Inkling2PrefillOpt.preGridTilesDn
        let nvGridNum: Int = nvTilesSel > 0
            ? nvTilesSel
            : (Inkling2PrefillOpt.preGridCompactMode == 1 ? 128
                : (Inkling2PrefillOpt.preGridCompactMode == 2 ? 160 : 0))
        let mxBaseGridNum: Int = up
            ? (Inkling2PrefillOpt.preGridTilesNum > 0
                ? Inkling2PrefillOpt.preGridTilesNum
                : (Inkling2PrefillOpt.preGridCompactMode == 1 ? 128
                    : (Inkling2PrefillOpt.preGridCompactMode == 2 ? 160 : 0)))
            : (Inkling2PrefillOpt.preMxGridTilesDn > 0
                ? Inkling2PrefillOpt.preMxGridTilesDn
                : (Inkling2PrefillOpt.preGridCompactMode == 1 ? 128
                    : (Inkling2PrefillOpt.preGridCompactMode == 2 ? 160 : 0)))
        let gridNum = isMx
            ? (Inkling2PrefillOpt.preMxGridCompact ? (mxBaseGridNum > 0 ? mxBaseGridNum : 160) : 0)
            : nvGridNum
        let gridTiles = (gridNum > 0 && gridNum < 256)
            ? min(maxTiles, max(1, (maxTiles * gridNum + 255) / 256))
            : maxTiles
        if let wideScales {
            let groups = bank.outputs / 128
            let flags = (up ? 1 : 0) | (gridXY ? 4 : 0)
                | (banded ? 8 : 0) | (colBand << 4)
            let key = Key(kind: (1 << 37) | flags, format: maxTiles, n: bank.outputs, k: bank.inputs,
                experts: bank.experts, topK: topK, rows: pairs,
                tile: Tile(rows: 80, columns: 32, depth: 16, rowGroups: 1, columnGroups: 4, padding: 0))
            let launch = launches.launch(key) {
                wideStripKernel.prepare(
                    template: [
                        ("N", bank.outputs), ("K", bank.inputs), ("TOPK", topK),
                        ("UP", up), ("GRIDXY", gridXY),
                        ("BAND_16", banded), ("COL_BAND", colBand),
                    ],
                    grid: (128 * (gridXY ? groups : maxTiles), gridXY ? maxTiles : groups, 1),
                    threadGroup: (128, 1, 1),
                    outputShapes: [[up ? pairs + 16 : pairs, up ? bank.outputs / 2 : bank.outputs]],
                    outputDTypes: [.bfloat16])
            }
            return launch([input, tiles, order, pack.chunks, wideScales,
                bank.globalScale ?? constants.ones, caps])[0]
        }

        let compactGrid = gridTiles < maxTiles
        let cleanHint = !isMx && !allFit && !rankCB && effGatherBK > 0 && effUseACT
            && pfCleanTile && (cleanHintOverride ?? true) && pack.gsWithHint != nil
        let kind = (isMx ? 40 : 32) + (up ? 1 : 0) + (table ? 2 : 0) + (allFit ? 4 : 0)
            + (gridXY ? 64 : 0) + (fastDeq ? 128 : 0)
            + (interleave ? 256 : 0) + (inlineRaw ? 512 : 0)
            + (rankCB ? 1024 : 0) + (directRank ? 2048 : 0) + (mxBK64 ? 4096 : 0)
            + (effGatherBK == 32 ? 8192 : (effGatherBK == 16 ? 16384 : 0))
            + (effUseACT ? 32768 : 0) + (effTight << 16) + (registerUnpack ? 1 << 20 : 0)
            + (nvUnpack12Op ? 1 << 21 : 0) + (nvNarrowMul ? 1 << 22 : 0)
            + (compactGrid ? 1 << 23 : 0) + (nvUnpackBitrev ? 1 << 24 : 0) + (banded ? 1 << 25 : 0)
            + (colBand << 26) + (cleanHint ? 1 << 30 : 0)
        let tileDepth = effGatherBK > 0 ? effGatherBK : ((isMx && !mxBK64) ? 32 : 64)
        let key = Key(
            kind: kind, format: effLmode * 32 + effSgN * 4 + (compactGrid ? (gridTiles << 8) : 0),
            n: bank.outputs, k: bank.inputs, experts: bank.experts, topK: topK, rows: pairs,
            tile: Tile(rows: 64, columns: 32, depth: tileDepth, rowGroups: 2, columnGroups: effSgN, padding: 0))
        let gx = gridXY ? (nGroups * effThreads) : (gridTiles * effThreads)
        let gy = gridXY ? gridTiles : nGroups
        let outRows = up ? (pairs + (pairs < 32 ? 32 : 0)) : pairs
        let launch = launches.launch(key) {
            if isMx {
                return regNaxMXFP8Kernel.prepare(
                    template: [
                        ("N", bank.outputs), ("K", bank.inputs), ("E", bank.experts),
                        ("TOPK", topK), ("LMODE", effLmode), ("SGN", effSgN),
                        ("UP", up), ("TABLE", table), ("ALL_FIT", allFit), ("GRIDXY", gridXY),
                        ("FAST_DEQ", fastDeq), ("INTERLEAVE_FLAG", interleave),
                        ("INLINE_RAW", inlineRaw), ("BK64", mxBK64),
                        ("GATHER_BK", effGatherBK), ("USE_ACT", effUseACT), ("TIGHT", effTight),
                        ("COMPACT_GRID", compactGrid), ("COL_BAND", colBand),
                    ],
                    grid: (gx, gy, 1), threadGroup: (effThreads, 1, 1),
                    outputShapes: [[outRows, up ? bank.outputs / 2 : bank.outputs]],
                    outputDTypes: [.bfloat16])
            } else {
                return regNaxNVFP4Kernel.prepare(
                    template: [
                        ("N", bank.outputs), ("K", bank.inputs), ("E", bank.experts),
                        ("TOPK", topK), ("LMODE", effLmode), ("SGN", effSgN),
                        ("UP", up), ("TABLE", table), ("ALL_FIT", allFit), ("GRIDXY", gridXY),
                        ("FAST_DEQ", fastDeq), ("INTERLEAVE_FLAG", interleave),
                        ("INLINE_RAW", inlineRaw), ("RANK_CB", rankCB), ("DIRECT_RANK", directRank),
                        ("REGISTER_UNPACK", registerUnpack), ("UNPACK_12OP", nvUnpack12Op),
                        ("UNPACK_BITREV", nvUnpackBitrev), ("NARROW_MUL", nvNarrowMul),
                        ("GATHER_BK", effGatherBK), ("USE_ACT", effUseACT), ("TIGHT", effTight),
                        ("COMPACT_GRID", compactGrid), ("BAND_16", banded), ("COL_BAND", colBand),
                        ("CLEAN_HINT", cleanHint),
                    ],
                    grid: (gx, gy, 1), threadGroup: (effThreads, 1, 1),
                    outputShapes: [[outRows, up ? bank.outputs / 2 : bank.outputs]],
                    outputDTypes: [.bfloat16])
            }
        }
        let gsArg = cleanHint ? (pack.gsWithHint ?? bank.globalScale ?? constants.ones) : (bank.globalScale ?? constants.ones)
        return isMx
            ? launch([input, tiles, order, pack.chunks, bank.scales ?? constants.bytes, caps])[0]
            : launch([
                input, tiles, order, pack.chunks, bank.scales ?? constants.bytes,
                gsArg, caps, pack.rankLut ?? constants.bf16Zeros64,
            ])[0]
    }

    private static func runPlanWideSplit(
        flatIndices: MLXArray, rows: Int, pairs: Int, experts: Int, topK: Int
    ) -> [MLXArray] {
        let narrowCap = max(2, min(experts, pairs))
        let hotCap = max(2, pairs / 49 + 1)
        let bmUp = pfWideDbuf ? 64 : 80
        let bmDn = pfWideDbuf ? 64 : 96
        let key = Key(
            kind: 1 << 40, format: narrowCap, n: hotCap, k: bmUp,
            experts: experts, topK: topK, rows: rows, tile: Tile())
        return launches.launch(key) {
            planWideSplitKernel.prepare(
                template: [("E", experts), ("BM_UP", bmUp), ("BM_DN", bmDn)],
                grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
                outputShapes: [
                    [narrowCap * 4], [hotCap * 4], [narrowCap * 4], [hotCap * 4],
                    [pairs], [pairs],
                ],
                outputDTypes: [.int32, .int32, .int32, .int32, .int32, .int32])
        }([flatIndices])
    }

    private static func runWideStripSplitOne(
        _ input: MLXArray, narrowTiles: MLXArray, hotTiles: MLXArray, order: MLXArray,
        bank: Bank, pack: RegNaxBank, topK: Int, pairs: Int, narrowCap: Int, hotCap: Int,
        up: Bool, traversalOverride: GateUpTraversal? = nil, cleanHintOverride: Bool? = nil,
        caps: MLXArray
    ) -> MLXArray {
        let isMx = bank.format == .mxfp8
        let cfg = regNaxConfig(up: up)
        let tuned = up && !isMx && pairs >= 24 * bank.experts && pairs <= 40 * bank.experts
        let dnEnvOverride = GateUpTraversal.fromEnv(
            isMx ? Inkling2PrefillOpt.preDnColBandMX : Inkling2PrefillOpt.preDnColBandNV)
        let dnTuned = !up && pairs >= 16 * bank.experts
        let traversal = traversalOverride
            ?? (up
                ? (tuned ? pack.gateUpTraversal : nil)
                : (dnTuned ? (dnEnvOverride ?? pack.downTraversal) : nil))
        let colBand = traversal?.colBand ?? 0
        let gridXY = traversal.map { $0 != .tilesFirst && $0.colBand == 0 } ?? cfg.gridXY
        let banded = traversal == .bands16
        let allFit = isMx && pack.allFit
        let cleanHint = isMx
            ? (!allFit && pfCleanTile && (cleanHintOverride ?? true) && pack.mxHint != nil)
            : (pfCleanTile && (cleanHintOverride ?? true) && pack.gsWithHint != nil)
        let groups = bank.outputs / 128
        let flags = (up ? 1 : 0) | (cleanHint ? 2 : 0) | (gridXY ? 4 : 0)
            | (banded ? 8 : 0) | (allFit ? 16 : 0) | (colBand << 5)
        let rawS = bank.scales ?? constants.bytes
        if isMx {
            let narrowKey = Key(
                kind: (1 << 41) | flags, format: narrowCap, n: bank.outputs, k: bank.inputs,
                experts: bank.experts, topK: topK, rows: pairs,
                tile: Tile(rows: 48, columns: 32, depth: 16, rowGroups: 1, columnGroups: 4, padding: 0))
            let narrowLaunch = launches.launch(narrowKey) {
                wideStripMXNarrowKernel.prepare(
                    template: [
                        ("N", bank.outputs), ("K", bank.inputs), ("E", bank.experts), ("TOPK", topK),
                        ("UP", up), ("GRIDXY", gridXY), ("BAND_16", banded), ("COL_BAND", colBand),
                        ("ALL_FIT", allFit), ("CLEAN_HINT", cleanHint),
                    ],
                    grid: (128 * (gridXY ? groups : narrowCap), gridXY ? narrowCap : groups, 1),
                    threadGroup: (128, 1, 1),
                    outputShapes: [[up ? pairs + 16 : pairs, up ? bank.outputs / 2 : bank.outputs]],
                    outputDTypes: [.bfloat16])
            }
            let hotRows = pfWideDbuf ? 64 : (up ? 80 : 96)
            let hotKey = Key(
                kind: (1 << 42) | flags, format: hotCap, n: bank.outputs, k: bank.inputs,
                experts: bank.experts, topK: topK, rows: pairs,
                tile: Tile(rows: hotRows, columns: 32, depth: 16, rowGroups: 1, columnGroups: 4, padding: 0))
            let hotLaunch = launches.launch(hotKey) {
                wideStripMXHotKernel.prepare(
                    template: [
                        ("N", bank.outputs), ("K", bank.inputs), ("E", bank.experts), ("TOPK", topK),
                        ("UP", up), ("GRIDXY", gridXY), ("BAND_16", banded), ("COL_BAND", colBand),
                        ("ALL_FIT", allFit), ("CLEAN_HINT", cleanHint),
                    ],
                    grid: (128 * (gridXY ? groups : hotCap), gridXY ? hotCap : groups, 1),
                    threadGroup: (128, 1, 1),
                    outputShapes: [[1]],
                    outputDTypes: [.uint8])
            }
            let hintArg = cleanHint ? (pack.mxHint ?? constants.u32Zeros) : constants.u32Zeros
            let narrowOut = narrowLaunch([input, narrowTiles, order, pack.chunks, rawS, hintArg, caps])[0]
            let hotDone = hotLaunch([input, hotTiles, order, pack.chunks, rawS, hintArg, caps, narrowOut])[0]
            return depends(input: narrowOut, dependencies: [hotDone])
        }
        let narrowKey = Key(
            kind: (1 << 38) | flags, format: narrowCap, n: bank.outputs, k: bank.inputs,
            experts: bank.experts, topK: topK, rows: pairs,
            tile: Tile(rows: 48, columns: 32, depth: 16, rowGroups: 1, columnGroups: 4, padding: 0))
        let narrowLaunch = launches.launch(narrowKey) {
            wideStripNarrowKernel.prepare(
                template: [
                    ("N", bank.outputs), ("K", bank.inputs), ("E", bank.experts), ("TOPK", topK),
                    ("UP", up), ("GRIDXY", gridXY), ("BAND_16", banded), ("COL_BAND", colBand),
                    ("CLEAN_HINT", cleanHint),
                ],
                grid: (128 * (gridXY ? groups : narrowCap), gridXY ? narrowCap : groups, 1),
                threadGroup: (128, 1, 1),
                outputShapes: [[up ? pairs + 16 : pairs, up ? bank.outputs / 2 : bank.outputs]],
                outputDTypes: [.bfloat16])
        }
        let hotRows = pfWideDbuf ? 64 : (up ? 80 : 96)
        let hotKey = Key(
            kind: (1 << 39) | flags, format: hotCap, n: bank.outputs, k: bank.inputs,
            experts: bank.experts, topK: topK, rows: pairs,
            tile: Tile(rows: hotRows, columns: 32, depth: 16, rowGroups: 1, columnGroups: 4, padding: 0))
        let hotLaunch = launches.launch(hotKey) {
            wideStripHotKernel.prepare(
                template: [
                    ("N", bank.outputs), ("K", bank.inputs), ("E", bank.experts), ("TOPK", topK),
                    ("UP", up), ("GRIDXY", gridXY), ("BAND_16", banded), ("COL_BAND", colBand),
                    ("CLEAN_HINT", cleanHint),
                ],
                grid: (128 * (gridXY ? groups : hotCap), gridXY ? hotCap : groups, 1),
                threadGroup: (128, 1, 1),
                outputShapes: [[1]],
                outputDTypes: [.uint8])
        }
        let gsArg = cleanHint ? (pack.gsWithHint ?? bank.globalScale ?? constants.ones) : (bank.globalScale ?? constants.ones)
        let narrowOut = narrowLaunch([input, narrowTiles, order, pack.chunks, rawS, gsArg, caps])[0]
        let hotDone = hotLaunch([input, hotTiles, order, pack.chunks, rawS, gsArg, caps, narrowOut])[0]
        return depends(input: narrowOut, dependencies: [hotDone])
    }

    private static func expertsProjectedRegNax(
        _ x: MLXArray, flatIndices: MLXArray, topK: Int, gateUp: Bank, down: Bank,
        upPack: RegNaxBank, dnPack: RegNaxBank, gateCap: Float, upCap: Float,
        routerHist: (blkCnt: MLXArray, locRank: MLXArray)? = nil
    ) -> (projected: MLXArray, invOrder: MLXArray) {
        let rows = x.dim(0), pairs = rows * topK, experts = gateUp.experts
        let useTable = useActivationFactors && (Inkling2PrefillOpt.moePrefillOpt & 32) == 0
            && pairs >= 1024 && gateCap.isFinite && gateCap > 0 && upCap.isFinite && upCap > 0
        let wideSplit = upPack.wideSplit && dnPack.wideSplit && useTable && topK == 8
            && pairs >= 16 * experts && experts == 128 && x.dtype == .bfloat16
            && gateUp.format == down.format
            && (gateUp.format == .nvfp4 || gateUp.format == .mxfp8)
        if wideSplit {
            let narrowCap = max(2, min(experts, pairs))
            let hotCap = max(2, pairs / 49 + 1)
            let plan = runPlanWideSplit(
                flatIndices: flatIndices, rows: rows, pairs: pairs, experts: experts, topK: topK)
            Inkling2Diagnostics.section?("moe-sort", [plan[0], plan[4], plan[5]])
            let upCaps = constants.activationFactors(gateCap, upCap)
            let activated = runWideStripSplitOne(
                x, narrowTiles: plan[0], hotTiles: plan[1], order: plan[4],
                bank: gateUp, pack: upPack, topK: topK, pairs: pairs,
                narrowCap: narrowCap, hotCap: hotCap, up: true, caps: upCaps)
            if Inkling2Diagnostics.section != nil {
                Inkling2Diagnostics.section?("moe-gate-up+act", [activated[0 ..< pairs]])
            }
            let projected = runWideStripSplitOne(
                activated, narrowTiles: plan[2], hotTiles: plan[3], order: plan[4],
                bank: down, pack: dnPack, topK: topK, pairs: pairs,
                narrowCap: narrowCap, hotCap: hotCap, up: false, caps: constants.caps(gateCap, upCap))
            Inkling2Diagnostics.section?("moe-down", [projected])
            return (projected, plan[5])
        }
        let wide = upPack.wideScales != nil && dnPack.wideScales != nil && useTable && topK == 8
            && pairs >= 16 * experts && experts == 128 && x.dtype == .bfloat16
            && gateUp.format == .nvfp4 && down.format == .nvfp4
        let bm = wide ? 80 : 64
        let adaptOk = !wide && regNaxUsesAdapt && gateUp.outputs % 128 == 0 && down.outputs % 128 == 0
        let adaptMode = adaptOk ? regNaxAdaptMode : 0
        let maximumTiles = adaptMode > 0 ? (pairs / 32 + min(experts, pairs)) : (pairs / bm + min(experts, pairs))
        let plan = runPlan(
            flatIndices: flatIndices, rows: rows, pairs: pairs, experts: experts, topK: topK,
            bm: bm, adaptMode: adaptMode, maximumTiles: maximumTiles, routerHist: routerHist)
        Inkling2Diagnostics.section?("moe-sort", plan)

        let upCaps = useTable ? constants.activationFactors(gateCap, upCap) : constants.caps(gateCap, upCap)
        let upGatherBK = gatherRegBK(for: gateUp)
        let upInput: MLXArray
        if upGatherBK > 0 {
            upInput = x
        } else {
            let xSorted = runGatherX(x, order: plan[1], pairs: pairs, topK: topK)
            Inkling2Diagnostics.section?("moe-gather", [xSorted])
            upInput = xSorted
        }
        let activated = runRegNaxOne(
            upInput, tiles: plan[0], order: plan[1], bank: gateUp, pack: upPack,
            topK: topK, pairs: pairs, maxTiles: maximumTiles, up: true, table: useTable,
            gatherBK: upGatherBK, useACT: upGatherBK > 0, wideScales: wide ? upPack.wideScales : nil, caps: upCaps)
        if Inkling2Diagnostics.section != nil {
            Inkling2Diagnostics.section?("moe-gate-up+act", [(wide || pairs < 32) ? activated[0 ..< pairs] : activated])
        }
        let dnSpec = downBKSpec(for: down)
        let projected = runRegNaxOne(
            activated, tiles: plan[0], order: plan[1], bank: down, pack: dnPack,
            topK: topK, pairs: pairs, maxTiles: maximumTiles, up: false, table: false,
            gatherBK: dnSpec.bk, useACT: dnSpec.useACT, wideScales: wide ? dnPack.wideScales : nil, caps: constants.caps(gateCap, upCap))
        Inkling2Diagnostics.section?("moe-down", [projected])
        return (projected, plan[2])
    }

    private static let regNaxPackHeader = #"""
namespace rnaxp {
using namespace metal;
inline void lane_rows(uint nt, uint n_base, uint is_w13, thread uint* rows) {
    if (is_w13 != 0u) {
        const uint g0 = nt * 16u + n_base;
        rows[0] = g0 * 2u; rows[1] = (g0 + 8u) * 2u;
        rows[2] = g0 * 2u + 1u; rows[3] = (g0 + 8u) * 2u + 1u;
    } else {
        const uint r0 = nt * 32u + n_base;
        rows[0] = r0; rows[1] = r0 + 8u; rows[2] = r0 + 16u; rows[3] = r0 + 24u;
    }
}
inline uint pack_bitrev_u32(uint t) {
    const uint u = ((t << 1u) & 0x1E1E1E1Eu) + 0x70707070u;
    const uint v = ((t >> 3u) & 0x1E1E1E1Eu) + 0x70707070u;
    return (u & 0x8E8E8E8Eu) | metal::reverse_bits(v & 0x8E8E8E8Eu);
}
}

"""#

    static let regNaxHeader = #"""
#include <metal_simdgroup>
#if defined(__HAVE_PACKED_NUMERIC__) && defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 410)
#include <metal_packed_numeric>
#endif
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
namespace rnax {
using namespace metal;
using namespace mpp::tensor_ops;

template <typename T> using strip_as_t = metal::remove_addrspace_t<T>;

__attribute__((unused)) constant bfloat E2M1_BF[16] = {
    0.0bf, 0.5bf, 1.0bf, 1.5bf, 2.0bf, 3.0bf, 4.0bf, 6.0bf,
   -0.0bf,-0.5bf,-1.0bf,-1.5bf,-2.0bf,-3.0bf,-4.0bf,-6.0bf
};

__attribute__((always_inline))
inline vec<bfloat, 4> hw_e4m3x4_bf(uchar4 c) {
#if defined(__HAVE_PACKED_NUMERIC__) && defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 410)
    return unpack<bfloat>(packed_metal_fp8_e4m3<4>(as_type<packed_vec<uchar, 4>>(c)));
#else
    const uint s0 = ((uint(c.x) & 0x7Fu) << 7u) | ((uint(c.x) & 0x80u) << 8u);
    const uint s1 = ((uint(c.y) & 0x7Fu) << 7u) | ((uint(c.y) & 0x80u) << 8u);
    const uint s2 = ((uint(c.z) & 0x7Fu) << 7u) | ((uint(c.z) & 0x80u) << 8u);
    const uint s3 = ((uint(c.w) & 0x7Fu) << 7u) | ((uint(c.w) & 0x80u) << 8u);
    const half4 h = half4(as_type<half>(ushort(s0)), as_type<half>(ushort(s1)),
                          as_type<half>(ushort(s2)), as_type<half>(ushort(s3))) * 256.0h;
    return vec<bfloat, 4>(bfloat(h.x), bfloat(h.y), bfloat(h.z), bfloat(h.w));
#endif
}

__attribute__((always_inline))
inline half4 hw_e4m3x4_h128(uchar4 c) {
#if defined(__HAVE_PACKED_NUMERIC__) && defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 410)
    return unpack<half>(packed_metal_fp8_e4m3<4>(as_type<packed_vec<uchar, 4>>(c))) * 128.0h;
#else
    const uint s0 = ((uint(c.x) & 0x7Fu) << 7u) | ((uint(c.x) & 0x80u) << 8u);
    const uint s1 = ((uint(c.y) & 0x7Fu) << 7u) | ((uint(c.y) & 0x80u) << 8u);
    const uint s2 = ((uint(c.z) & 0x7Fu) << 7u) | ((uint(c.z) & 0x80u) << 8u);
    const uint s3 = ((uint(c.w) & 0x7Fu) << 7u) | ((uint(c.w) & 0x80u) << 8u);
    return half4(as_type<half>(ushort(s0)), as_type<half>(ushort(s1)),
                 as_type<half>(ushort(s2)), as_type<half>(ushort(s3))) * 32768.0h;
#endif
}

__attribute__((always_inline))
inline void hw_e4m3x8_bf(uint2 v, thread vec<bfloat, 4>& lo, thread vec<bfloat, 4>& hi) {
#if defined(__HAVE_PACKED_NUMERIC__) && defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 410)
    vec<bfloat, 8> u = unpack<bfloat>(packed_metal_fp8_e4m3<8>(as_type<packed_vec<uchar, 8>>(v)));
    lo = vec<bfloat, 4>(u[0], u[1], u[2], u[3]);
    hi = vec<bfloat, 4>(u[4], u[5], u[6], u[7]);
#else
    lo = hw_e4m3x4_bf(as_type<uchar4>(v.x));
    hi = hw_e4m3x4_bf(as_type<uchar4>(v.y));
#endif
}

template <int LMODE, int SGN, int N, bool INTERLEAVE_FLAG = false>
__attribute__((always_inline))
inline bool assign_tile(uint cnt, uint flag, uint sgid, uint xblk,
                        thread uint& nt, thread uint& m_off, thread uint& m_rem) {
    constexpr uint N_TILES = uint(N >> 5);
    if constexpr (LMODE == 0) {
        m_off = (sgid / uint(SGN)) * 32u;
        if (m_off >= cnt) return false;
        m_rem = min(32u, cnt - m_off);
        nt = xblk * uint(SGN) + (sgid % uint(SGN));
    } else if (flag == 0u) {
        m_off = 0u; m_rem = cnt;
        nt = xblk * 4u + sgid;
    } else {
        m_off = (sgid >> 1u) * 32u;
        if (m_off >= cnt) return false;
        m_rem = min(32u, cnt - m_off);
        if constexpr (INTERLEAVE_FLAG) {
            nt = xblk * 4u + ((flag == 2u) ? 2u : 0u) + (sgid & 1u);
        } else {
            nt = ((flag == 2u) ? (N_TILES >> 1u) : 0u) + xblk * 2u + (sgid & 1u);
        }
    }
    return nt < N_TILES;
}

template <typename WCT>
__attribute__((always_inline))
inline void dec_w_bf_sc(vec<bfloat, 4> sc, uint p0, uint p1, ushort b,
                        threadgroup const vec<bfloat, 2>* tg_lut, thread WCT& wCT) {
    const vec<bfloat, 2> l0 = tg_lut[p0 & 255u] * sc[0],        h0 = tg_lut[(p0 >> 8u) & 255u] * sc[0];
    const vec<bfloat, 2> l1 = tg_lut[(p0 >> 16u) & 255u] * sc[1], h1 = tg_lut[(p0 >> 24u) & 255u] * sc[1];
    const vec<bfloat, 2> l2 = tg_lut[p1 & 255u] * sc[2],        h2 = tg_lut[(p1 >> 8u) & 255u] * sc[2];
    const vec<bfloat, 2> l3 = tg_lut[(p1 >> 16u) & 255u] * sc[3], h3 = tg_lut[(p1 >> 24u) & 255u] * sc[3];
    wCT[b+0u]=l0[0]; wCT[b+1u]=l0[1]; wCT[b+2u]=h0[0]; wCT[b+3u]=h0[1];
    wCT[b+4u]=l1[0]; wCT[b+5u]=l1[1]; wCT[b+6u]=h1[0]; wCT[b+7u]=h1[1];
    wCT[b+8u]=l2[0]; wCT[b+9u]=l2[1]; wCT[b+10u]=h2[0]; wCT[b+11u]=h2[1];
    wCT[b+12u]=l3[0]; wCT[b+13u]=l3[1]; wCT[b+14u]=h3[0]; wCT[b+15u]=h3[1];
}

template <bool UNPACK_12OP = false, bool UNPACK_BITREV = false, typename WCT>
__attribute__((always_inline))
inline void dec_w_bitf8(float4 sc14, uint p0, uint p1, ushort b, thread WCT& wCT) {
    const float2 s01 = float2(sc14[0], sc14[1]);
    const float2 s23 = float2(sc14[2], sc14[3]);
    auto pair = [&](uint t, float2 sf, ushort off) __attribute__((always_inline)) {
        float2 v0, v1, v2, v3;
        if constexpr (UNPACK_BITREV) {
            const uint r = metal::reverse_bits(t);
            v0 = float2(as_type<half2>((t << 8u) & 0x8E008E00u)) * sf;
            v1 = float2(as_type<half2>((r << 8u) & 0x8E008E00u)) * sf;
            v2 = float2(as_type<half2>(t & 0x8E008E00u)) * sf;
            v3 = float2(as_type<half2>(r & 0x8E008E00u)) * sf;
        } else if constexpr (UNPACK_12OP) {
            const uint u = ((t << 1u) & 0x1E1E1E1Eu) + 0x70707070u;
            const uint v = ((t >> 3u) & 0x1E1E1E1Eu) + 0x70707070u;
            v0 = float2(as_type<half2>((u & 0x008E008Eu) << 8u)) * sf;
            v1 = float2(as_type<half2>((v & 0x008E008Eu) << 8u)) * sf;
            v2 = float2(as_type<half2>(u & 0x8E008E00u)) * sf;
            v3 = float2(as_type<half2>(v & 0x8E008E00u)) * sf;
        } else {
            v0 = float2(as_type<half2>((((t << 9u) & 0x1E001E00u) + 0x70007000u) & 0x8E008E00u)) * sf;
            v1 = float2(as_type<half2>((((t << 5u) & 0x1E001E00u) + 0x70007000u) & 0x8E008E00u)) * sf;
            v2 = float2(as_type<half2>((((t << 1u) & 0x1E001E00u) + 0x70007000u) & 0x8E008E00u)) * sf;
            v3 = float2(as_type<half2>((t & 0x80008000u) | ((t & 0x70007000u) >> 3u))) * sf;
        }
        wCT[off + 0u] = bfloat(v0.x); wCT[off + 4u] = bfloat(v0.y);
        wCT[off + 1u] = bfloat(v1.x); wCT[off + 5u] = bfloat(v1.y);
        wCT[off + 2u] = bfloat(v2.x); wCT[off + 6u] = bfloat(v2.y);
        wCT[off + 3u] = bfloat(v3.x); wCT[off + 7u] = bfloat(v3.y);
    };
    pair(p0, s01, b);
    pair(p1, s23, b + 8u);
}

template <bool UNPACK_12OP = false, bool UNPACK_BITREV = false, bool PAIR_CAST = false, typename WCT>
__attribute__((always_inline))
inline void dec_w_bitf8_narrow(half4 hs, uint p0, uint p1, ushort b, thread WCT& wCT) {
    const half2 s01 = half2(hs[0], hs[1]);
    const half2 s23 = half2(hs[2], hs[3]);
    auto pair = [&](uint t, half2 sf, ushort off) __attribute__((always_inline)) {
        half2 h0, h1, h2, h3;
        if constexpr (UNPACK_BITREV) {
            const uint r = metal::reverse_bits(t);
            h0 = as_type<half2>((t << 8u) & 0x8E008E00u);
            h1 = as_type<half2>((r << 8u) & 0x8E008E00u);
            h2 = as_type<half2>(t & 0x8E008E00u);
            h3 = as_type<half2>(r & 0x8E008E00u);
        } else if constexpr (UNPACK_12OP) {
            const uint u = ((t << 1u) & 0x1E1E1E1Eu) + 0x70707070u;
            const uint v = ((t >> 3u) & 0x1E1E1E1Eu) + 0x70707070u;
            h0 = as_type<half2>((u & 0x008E008Eu) << 8u);
            h1 = as_type<half2>((v & 0x008E008Eu) << 8u);
            h2 = as_type<half2>(u & 0x8E008E00u);
            h3 = as_type<half2>(v & 0x8E008E00u);
        } else {
            h0 = as_type<half2>((((t << 9u) & 0x1E001E00u) + 0x70007000u) & 0x8E008E00u);
            h1 = as_type<half2>((((t << 5u) & 0x1E001E00u) + 0x70007000u) & 0x8E008E00u);
            h2 = as_type<half2>((((t << 1u) & 0x1E001E00u) + 0x70007000u) & 0x8E008E00u);
            h3 = as_type<half2>((t & 0x80008000u) | ((t & 0x70007000u) >> 3u));
        }
        if constexpr (PAIR_CAST) {
            const auto v1 = vec<bfloat, 2>(h1 * sf);
            wCT[off + 1u] = v1.x; wCT[off + 5u] = v1.y;
            const auto v0 = vec<bfloat, 2>(h0 * sf);
            wCT[off + 0u] = v0.x; wCT[off + 4u] = v0.y;
            const auto v3 = vec<bfloat, 2>(h3 * sf);
            wCT[off + 3u] = v3.x; wCT[off + 7u] = v3.y;
            const auto v2 = vec<bfloat, 2>(h2 * sf);
            wCT[off + 2u] = v2.x; wCT[off + 6u] = v2.y;
        } else {
            h0 *= sf; h1 *= sf; h2 *= sf; h3 *= sf;
            wCT[off + 0u] = bfloat(h0.x); wCT[off + 4u] = bfloat(h0.y);
            wCT[off + 1u] = bfloat(h1.x); wCT[off + 5u] = bfloat(h1.y);
            wCT[off + 2u] = bfloat(h2.x); wCT[off + 6u] = bfloat(h2.y);
            wCT[off + 3u] = bfloat(h3.x); wCT[off + 7u] = bfloat(h3.y);
        }
    };
    pair(p0, s01, b);
    pair(p1, s23, b + 8u);
}

template <bool REGISTER_UNPACK, bool UNPACK_12OP = false, bool NARROW_MUL = false, bool UNPACK_BITREV = false, bool PAIR_CAST = false, typename WCT>
__attribute__((always_inline))
inline void gather_weights(uint2 scale_raw, uint p0, uint p1, ushort offset,
                           threadgroup const vec<bfloat, 2>* lut, thread WCT& dest) {
    if constexpr (REGISTER_UNPACK) {
        if constexpr (NARROW_MUL) {
            dec_w_bitf8_narrow<UNPACK_12OP, UNPACK_BITREV, PAIR_CAST>(as_type<half4>(scale_raw), p0, p1, offset, dest);
        } else {
            dec_w_bitf8<UNPACK_12OP, UNPACK_BITREV>(float4(as_type<vec<bfloat, 4>>(scale_raw)) * 16384.0f, p0, p1, offset, dest);
        }
    } else {
        dec_w_bf_sc(as_type<vec<bfloat, 4>>(scale_raw), p0, p1, offset, lut, dest);
    }
}

template <typename WCT>
__attribute__((always_inline))
inline void dec_w_bf(uint s, uint p0, uint p1, ushort b,
                     threadgroup const vec<bfloat, 2>* tg_lut, thread WCT& wCT) {
    const vec<bfloat, 4> sc = hw_e4m3x4_bf(as_type<uchar4>(s));
    const vec<bfloat, 2> l0 = tg_lut[p0 & 255u] * sc[0],        h0 = tg_lut[(p0 >> 8u) & 255u] * sc[0];
    const vec<bfloat, 2> l1 = tg_lut[(p0 >> 16u) & 255u] * sc[1], h1 = tg_lut[p0 >> 24u] * sc[1];
    const vec<bfloat, 2> l2 = tg_lut[p1 & 255u] * sc[2],        h2 = tg_lut[(p1 >> 8u) & 255u] * sc[2];
    const vec<bfloat, 2> l3 = tg_lut[(p1 >> 16u) & 255u] * sc[3], h3 = tg_lut[p1 >> 24u] * sc[3];
    wCT[b+0u]=l0[0]; wCT[b+1u]=l0[1]; wCT[b+2u]=h0[0]; wCT[b+3u]=h0[1];
    wCT[b+4u]=l1[0]; wCT[b+5u]=l1[1]; wCT[b+6u]=h1[0]; wCT[b+7u]=h1[1];
    wCT[b+8u]=l2[0]; wCT[b+9u]=l2[1]; wCT[b+10u]=h2[0]; wCT[b+11u]=h2[1];
    wCT[b+12u]=l3[0]; wCT[b+13u]=l3[1]; wCT[b+14u]=h3[0]; wCT[b+15u]=h3[1];
}

template <bool UP, bool TABLE, bool USE_INV, int N, typename CT, typename CapsPtr>
__attribute__((always_inline))
inline void store_ct(
    thread CT& cT, uint base_row, uint r_lo, uint r_hi, uint m_blk, uint nt, float inv,
    CapsPtr caps, device bfloat* out
) {
    const uint c0 = uint(cT.get_multidimensional_index(ushort(0))[0]);
    const float gc = (UP && !TABLE) ? caps[0] : 1.0f;
    const float uc = (UP && !TABLE) ? caps[1] : 1.0f;
    #pragma clang loop unroll(full)
    for (uint mb = 0u; mb < m_blk; ++mb) {
        const ushort base = ushort(mb * 16u);
        #pragma clang loop unroll(full)
        for (uint hi = 0u; hi < 2u; ++hi) {
            const ushort off = ushort(base + hi * 4u);
            const uint gr = base_row + uint(cT.get_multidimensional_index(off)[1]);
            if (gr < r_lo || gr >= r_hi) continue;
            if constexpr (UP) {
                vec<bfloat, 4> o;
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    const bfloat g = static_cast<bfloat>(USE_INV ? (cT[off + j] * inv) : cT[off + j]);
                    const bfloat u = static_cast<bfloat>(USE_INV ? (cT[off + 8 + j] * inv) : cT[off + 8 + j]);
                    if constexpr (TABLE) o[j] = static_cast<bfloat>(caps[as_type<ushort>(g)] * caps[65536u + as_type<ushort>(u)]);
                    else o[j] = static_cast<bfloat>(inkling_prefill_act::gate(float(g), gc) * inkling_prefill_act::up(float(u), uc));
                }
                *(device vec<bfloat, 4>*)(out + size_t(gr) * uint(N >> 1) + nt * 16u + c0) = o;
            } else {
                device bfloat* dst = out + size_t(gr) * uint(N) + nt * 32u + c0;
                vec<bfloat, 4> o0, o1;
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    o0[j] = static_cast<bfloat>(USE_INV ? (cT[off + j] * inv) : cT[off + j]);
                    o1[j] = static_cast<bfloat>(USE_INV ? (cT[off + 8 + j] * inv) : cT[off + 8 + j]);
                }
                *(device vec<bfloat, 4>*)(dst) = o0;
                *(device vec<bfloat, 4>*)(dst + 16) = o1;
            }
        }
    }
}

template <ushort BASE, bool USE_ORDER, typename ACT>
__attribute__((always_inline))
inline uint a_group_off(
    thread const ACT& aCT, const device int* order,
    uint r_lo, uint r_hi, uint K_dim, uint topk
) {
    const auto c = aCT.get_multidimensional_index(BASE);
    const uint gr = min(r_lo + uint(c[1]), r_hi - 1u);
    const uint row = USE_ORDER ? (uint(order[gr]) / topk) : gr;
    return row * K_dim + uint(c[0]);
}

template <ushort BASE, typename ACT>
__attribute__((always_inline))
inline void load_a4(thread ACT& aCT, const device bfloat* xk, uint off) {
    const vec<bfloat, 4> v = *reinterpret_cast<const device vec<bfloat, 4>*>(xk + off);
    aCT[BASE + 0u] = v[0];
    aCT[BASE + 1u] = v[1];
    aCT[BASE + 2u] = v[2];
    aCT[BASE + 3u] = v[3];
}

template <int M0, typename ACT>
__attribute__((always_inline))
inline void load_act_bk32(
    thread ACT& aCT, const device bfloat* xk,
    uint o0, uint o1, uint o2, uint o3, uint o4, uint o5, uint o6, uint o7
) {
    load_a4<0u>(aCT, xk, o0);  load_a4<4u>(aCT, xk, o1);
    load_a4<8u>(aCT, xk, o2);  load_a4<12u>(aCT, xk, o3);
    if constexpr (M0 == 32) {
        load_a4<16u>(aCT, xk, o4); load_a4<20u>(aCT, xk, o5);
        load_a4<24u>(aCT, xk, o6); load_a4<28u>(aCT, xk, o7);
    }
}

inline uint load_hint_u32(const device float* gs, uint idx) {
    return reinterpret_cast<const device uint*>(gs)[idx];
}
inline uint load_hint_u32(const constant float* gs, uint idx) {
    return reinterpret_cast<const constant uint*>(gs)[idx];
}

template <int M0, typename ACT>
__attribute__((always_inline))
inline void load_act_bk16(
    thread ACT& aCT, const device bfloat* xk,
    uint o0, uint o1, uint o2, uint o3
) {
    load_a4<0u>(aCT, xk, o0); load_a4<4u>(aCT, xk, o1);
    if constexpr (M0 == 32) {
        load_a4<8u>(aCT, xk, o2); load_a4<12u>(aCT, xk, o3);
    }
}
}  // namespace rnax

"""#

    // Fast coalesced gather of x[order[row] / TOPK] -> [pairs + 64, K] BF16 (0.022 ms/visit)
    private static let gatherXKernel = MLXFast.metalKernel(
        name: "inkling2_regnax_gather_x",
        inputNames: ["x", "order"], outputNames: ["out"],
        source: #"""
const uint row = threadgroup_position_in_grid.y, tid = thread_index_in_threadgroup, nt = threads_per_threadgroup.x;
const uint pairs = uint(order_shape[0]);
constexpr uint K8 = uint(K >> 3);
device uint4* d = reinterpret_cast<device uint4*>(out + size_t(row) * uint(K));
if (row < pairs) {
    const device uint4* s = reinterpret_cast<const device uint4*>(x + size_t(uint(order[row]) / uint(TOPK)) * uint(K));
    for (uint i = tid; i < K8; i += nt) d[i] = s[i];
} else {
    for (uint i = tid; i < K8; i += nt) d[i] = uint4(0u);
}
"""#)

    // Load-time GPU packer: NVFP4 -> [E, N/32, K/384, 416] uint4 (32 u4 sc5 + 6*64 u4 weights)
    private static let regNaxPackNVFP4Kernel = MLXFast.metalKernel(
        name: "inkling2_regnax_pack_nvfp4",
        inputNames: ["src_w", "src_s", "prm"], outputNames: ["dst"],
        source: #"""
const uint E = prm[0], N = prm[1], K = prm[2], is_w13 = prm[3], n_chunks = K / 384u;
const uint ch = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
const uint nt = threadgroup_position_in_grid.y, e = threadgroup_position_in_grid.z, lane = thread_index_in_simdgroup;
if (ch >= n_chunks || nt >= (N >> 5u) || e >= E) return;
const uint n_base = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
const uint k_base = ((lane & 1u) * 4u) | (((lane >> 3u) & 1u) * 8u);
const uint k_slot = (lane & 1u) | (((lane >> 3u) & 1u) << 1u);
const device ushort* sw = reinterpret_cast<const device ushort*>(src_w);
device uint4* d4 = reinterpret_cast<device uint4*>(dst);
uint rows[4]; rnaxp::lane_rows(nt, n_base, is_w13, rows);
const ulong er0 = ulong(e) * N, ch_off = ((ulong(e) * (N >> 5u) + nt) * n_chunks + ch) * 416ul;
uint scw[4];
for (uint ni = 0u; ni < 4u; ++ni) {
    const ulong sr = (er0 + rows[ni]) * (K >> 4u) + ulong(ch * 24u);
    uint vals[6], lmn = 255u, lmx = 0u;
    for (uint r = 0u; r < 6u; ++r) { const uint v = uint(src_s[sr + r * 4u + k_slot]); vals[r] = v; lmn = min(lmn, v); lmx = max(lmx, v); }
    uint cmn = min(lmn, simd_shuffle_xor(lmn, 1u)); cmn = min(cmn, simd_shuffle_xor(cmn, 8u));
    uint cmx = max(lmx, simd_shuffle_xor(lmx, 1u)); cmx = max(cmx, simd_shuffle_xor(cmx, 8u));
    const bool fits = (cmx - cmn <= 31u) && (cmn < 255u);
    const uint base_u8 = fits ? cmn : 255u;
    uint w = ((base_u8 >> (k_slot * 2u)) & 3u) << 30u;
    if (fits) for (uint r = 0u; r < 6u; ++r) w |= ((vals[r] - base_u8) & 31u) << (r * 5u);
    scw[ni] = w;
}
d4[ch_off + lane] = uint4(scw[0], scw[1], scw[2], scw[3]);
for (uint r = 0u; r < 6u; ++r) {
    uint ww[8];
    for (uint ki = 0u; ki < 4u; ++ki) {
        const ulong c = ulong((ch * 6u + r) * 64u + ki * 16u + k_base) >> 2u;
        uint w0v = uint(sw[(er0 + rows[0]) * (K >> 2u) + c]) | (uint(sw[(er0 + rows[1]) * (K >> 2u) + c]) << 16u);
        uint w1v = uint(sw[(er0 + rows[2]) * (K >> 2u) + c]) | (uint(sw[(er0 + rows[3]) * (K >> 2u) + c]) << 16u);
        if constexpr (BITREV) { w0v = rnaxp::pack_bitrev_u32(w0v); w1v = rnaxp::pack_bitrev_u32(w1v); }
        ww[ki * 2u + 0u] = w0v;
        ww[ki * 2u + 1u] = w1v;
    }
    const ulong wb = ch_off + 32ul + ulong(r) * 64ul;
    d4[wb + lane * 2u + 0u] = uint4(ww[0], ww[1], ww[2], ww[3]);
    d4[wb + lane * 2u + 1u] = uint4(ww[4], ww[5], ww[6], ww[7]);
}
"""#, header: regNaxPackHeader)

    private static let regNaxVerifyNVFP4Kernel = MLXFast.metalKernel(
        name: "inkling2_regnax_verify_nvfp4",
        inputNames: ["src_w", "src_s", "packed", "prm"], outputNames: ["stats"],
        source: #"""
const uint E = prm[0], N = prm[1], K = prm[2], is_w13 = prm[3], n_chunks = K / 384u;
const uint ch = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
const uint nt = threadgroup_position_in_grid.y, e = threadgroup_position_in_grid.z, lane = thread_index_in_simdgroup;
if (ch >= n_chunks || nt >= (N >> 5u) || e >= E) return;
const uint n_base = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
const uint k_base = ((lane & 1u) * 4u) | (((lane >> 3u) & 1u) * 8u);
const uint k_slot = (lane & 1u) | (((lane >> 3u) & 1u) << 1u), sh_b = k_slot * 2u;
const device ushort* sw = reinterpret_cast<const device ushort*>(src_w);
const device uint4* pk4 = reinterpret_cast<const device uint4*>(packed);
uint rows[4]; rnaxp::lane_rows(nt, n_base, is_w13, rows);
const ulong er0 = ulong(e) * N, ch_off = ((ulong(e) * (N >> 5u) + nt) * n_chunks + ch) * 416ul;
const uint4 sc_pk = pk4[ch_off + lane];
const uint bp = ((sc_pk.x >> 30u) << sh_b) | (((sc_pk.y >> 30u) << sh_b) << 8u) |
                (((sc_pk.z >> 30u) << sh_b) << 16u) | (((sc_pk.w >> 30u) << sh_b) << 24u);
uint bases = bp | simd_shuffle_xor(bp, 1u); bases |= simd_shuffle_xor(bases, 8u);
const uint ba[4] = { bases & 255u, (bases >> 8u) & 255u, (bases >> 16u) & 255u, bases >> 24u };
const uint pa[4] = { sc_pk.x, sc_pk.y, sc_pk.z, sc_pk.w };
if ((ba[0] == 255u || ba[1] == 255u || ba[2] == 255u || ba[3] == 255u) && k_slot == 0u) {
    atomic_fetch_add_explicit((device atomic_uint*)(stats + 1), 1u, memory_order_relaxed);
    const uint hint_w = ((N >> 5u) + 31u) >> 5u;
    atomic_fetch_or_explicit((device atomic_uint*)(stats + 2u + e * hint_w + (nt >> 5u)), 1u << (nt & 31u), memory_order_relaxed);
}
uint err = 0u;
for (uint r = 0u; r < 6u; ++r) {
    const uint kt = ch * 6u + r;
    for (uint ni = 0u; ni < 4u; ++ni) {
        const uint es = uint(src_s[(er0 + rows[ni]) * (K >> 4u) + ulong(kt * 4u + k_slot)]);
        if (ba[ni] < 255u && (ba[ni] + ((pa[ni] >> (r * 5u)) & 31u)) != es) ++err;
    }
    const ulong wb = ch_off + 32ul + ulong(r) * 64ul;
    const uint4 w0 = pk4[wb + lane * 2u + 0u], w1 = pk4[wb + lane * 2u + 1u];
    const uint ww[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
    for (uint ki = 0u; ki < 4u; ++ki) {
        const ulong c = ulong(kt * 64u + ki * 16u + k_base) >> 2u;
        uint e0 = uint(sw[(er0 + rows[0]) * (K >> 2u) + c]) | (uint(sw[(er0 + rows[1]) * (K >> 2u) + c]) << 16u);
        uint e1 = uint(sw[(er0 + rows[2]) * (K >> 2u) + c]) | (uint(sw[(er0 + rows[3]) * (K >> 2u) + c]) << 16u);
        if constexpr (BITREV) { e0 = rnaxp::pack_bitrev_u32(e0); e1 = rnaxp::pack_bitrev_u32(e1); }
        if (ww[ki * 2u + 0u] != e0 || ww[ki * 2u + 1u] != e1) ++err;
    }
}
if (err != 0u) atomic_fetch_add_explicit((device atomic_uint*)stats, err, memory_order_relaxed);
"""#, header: regNaxPackHeader)

    // Load-time GPU packer: MXFP8 -> [E, N/32, K/288, 584] uint4 (8 u4 UE8M0-3b + 9*64 u4 weights)
    private static let regNaxPackMXFP8Kernel = MLXFast.metalKernel(
        name: "inkling2_regnax_pack_mxfp8",
        inputNames: ["src_w", "src_s", "prm"], outputNames: ["dst"],
        source: #"""
const uint E = prm[0], N = prm[1], K = prm[2], is_w13 = prm[3], n_chunks = K / 288u;
const uint ch = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
const uint nt = threadgroup_position_in_grid.y, e = threadgroup_position_in_grid.z, lane = thread_index_in_simdgroup;
if (ch >= n_chunks || nt >= (N >> 5u) || e >= E) return;
const uint n_base = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
const uint k_base = ((lane & 1u) * 4u) | (((lane >> 3u) & 1u) * 8u);
const uint k_slot = (lane & 1u) | (((lane >> 3u) & 1u) << 1u);
device uint4* d4 = reinterpret_cast<device uint4*>(dst);
uint rows[4]; rnaxp::lane_rows(nt, n_base, is_w13, rows);
const ulong er0 = ulong(e) * N, ch_off = ((ulong(e) * (N >> 5u) + nt) * n_chunks + ch) * 584ul;
const ulong sr = (er0 + rows[k_slot]) * (K >> 5u) + ulong(ch * 9u);
uint vals[9], mn = 255u, mx = 0u;
for (uint r = 0u; r < 9u; ++r) { const uint v = uint(src_s[sr + r]); vals[r] = v; mn = min(mn, v); mx = max(mx, v); }
const bool fits = (mn >= 96u) && (mn - 96u < 31u) && (mx - mn <= 7u);
uint sc_pk = fits ? ((mn - 96u) << 27u) : (31u << 27u);
if (fits) for (uint r = 0u; r < 9u; ++r) sc_pk |= ((vals[r] - mn) & 7u) << (r * 3u);
reinterpret_cast<device uint*>(d4 + ch_off)[lane] = sc_pk;
for (uint r = 0u; r < 9u; ++r) {
    const ulong c0 = ulong((ch * 9u + r) * 32u + k_base) >> 2u, c1 = c0 + 4ul;
    const ulong wb = ch_off + 8ul + ulong(r) * 64ul, stride = K >> 2u;
    d4[wb + lane * 2u + 0u] = uint4(src_w[(er0 + rows[0]) * stride + c0], src_w[(er0 + rows[0]) * stride + c1],
                                    src_w[(er0 + rows[1]) * stride + c0], src_w[(er0 + rows[1]) * stride + c1]);
    d4[wb + lane * 2u + 1u] = uint4(src_w[(er0 + rows[2]) * stride + c0], src_w[(er0 + rows[2]) * stride + c1],
                                    src_w[(er0 + rows[3]) * stride + c0], src_w[(er0 + rows[3]) * stride + c1]);
}
"""#, header: regNaxPackHeader)

    private static let regNaxVerifyMXFP8Kernel = MLXFast.metalKernel(
        name: "inkling2_regnax_verify_mxfp8",
        inputNames: ["src_w", "src_s", "packed", "prm"], outputNames: ["stats"],
        source: #"""
const uint E = prm[0], N = prm[1], K = prm[2], is_w13 = prm[3], n_chunks = K / 288u;
const uint ch = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
const uint nt = threadgroup_position_in_grid.y, e = threadgroup_position_in_grid.z, lane = thread_index_in_simdgroup;
if (ch >= n_chunks || nt >= (N >> 5u) || e >= E) return;
const uint n_base = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
const uint k_base = ((lane & 1u) * 4u) | (((lane >> 3u) & 1u) * 8u);
const uint k_slot = (lane & 1u) | (((lane >> 3u) & 1u) << 1u);
const device uint4* pk4 = reinterpret_cast<const device uint4*>(packed);
uint rows[4]; rnaxp::lane_rows(nt, n_base, is_w13, rows);
const ulong er0 = ulong(e) * N, ch_off = ((ulong(e) * (N >> 5u) + nt) * n_chunks + ch) * 584ul;
const uint sc_pk = reinterpret_cast<const device uint*>(pk4 + ch_off)[lane], bcode = sc_pk >> 27u;
if (bcode >= 31u) {
    atomic_fetch_add_explicit((device atomic_uint*)(stats + 1), 1u, memory_order_relaxed);
    const uint hint_w = ((N >> 5u) + 31u) >> 5u;
    atomic_fetch_or_explicit((device atomic_uint*)(stats + 2u + e * hint_w + (nt >> 5u)), 1u << (nt & 31u), memory_order_relaxed);
}
const ulong sr = (er0 + rows[k_slot]) * (K >> 5u) + ulong(ch * 9u), stride = K >> 2u;
uint err = 0u;
for (uint r = 0u; r < 9u; ++r) {
    if (bcode < 31u && (96u + bcode + ((sc_pk >> (r * 3u)) & 7u)) != uint(src_s[sr + r])) ++err;
    const ulong c0 = ulong((ch * 9u + r) * 32u + k_base) >> 2u, c1 = c0 + 4ul;
    const ulong wb = ch_off + 8ul + ulong(r) * 64ul;
    const uint4 w0 = pk4[wb + lane * 2u + 0u], w1 = pk4[wb + lane * 2u + 1u];
    if (w0.x != src_w[(er0 + rows[0]) * stride + c0] || w0.y != src_w[(er0 + rows[0]) * stride + c1] ||
        w0.z != src_w[(er0 + rows[1]) * stride + c0] || w0.w != src_w[(er0 + rows[1]) * stride + c1] ||
        w1.x != src_w[(er0 + rows[2]) * stride + c0] || w1.y != src_w[(er0 + rows[2]) * stride + c1] ||
        w1.z != src_w[(er0 + rows[3]) * stride + c0] || w1.w != src_w[(er0 + rows[3]) * stride + c1]) ++err;
}
if (err != 0u) atomic_fetch_add_explicit((device atomic_uint*)stats, err, memory_order_relaxed);
"""#, header: regNaxPackHeader)

    // Load-time 256-bin E4M3 scale histogram for CB5_RANK (OPT bit 8)
    private static let regNaxScaleHistKernel = MLXFast.metalKernel(
        name: "inkling2_regnax_scale_hist",
        inputNames: ["sc", "prm"], outputNames: ["hist"],
        source: #"""
threadgroup atomic_uint tgHist[256];
const uint tid = thread_index_in_threadgroup;
atomic_store_explicit(&tgHist[tid], 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
const size_t totalU4 = size_t(prm[0]);
const size_t stride = size_t(threads_per_grid.x);
const device uint4* src = reinterpret_cast<const device uint4*>(sc);
for (size_t i = size_t(thread_position_in_grid.x); i < totalU4; i += stride) {
    const uint4 v = src[i];
    const uint ws[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint w = ws[j];
        atomic_fetch_add_explicit(&tgHist[w & 0xFFu], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&tgHist[(w >> 8) & 0xFFu], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&tgHist[(w >> 16) & 0xFFu], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&tgHist[w >> 24], 1u, memory_order_relaxed);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint c = atomic_load_explicit(&tgHist[tid], memory_order_relaxed);
if (c != 0u) atomic_fetch_add_explicit((device atomic_uint*)(hist + tid), c, memory_order_relaxed);
"""#)

    // Converts [64] E4M3 scale bytes -> [64] bfloat via exact rnax::hw_e4m3x4_bf (0-ULP guaranteed)
    private static let regNaxBuildScLutKernel = MLXFast.metalKernel(
        name: "inkling2_regnax_build_sc_lut",
        inputNames: ["lut_byte"], outputNames: ["out"],
        source: #"""
const uint tid = thread_index_in_threadgroup;
if (tid < 16u) {
    const uchar4 c = reinterpret_cast<const device uchar4*>(lut_byte)[tid];
    reinterpret_cast<device vec<bfloat, 4>*>(out)[tid] = rnax::hw_e4m3x4_bf(c);
}
"""#, header: activationHeader + "\n" + regNaxHeader)

    // Load-time GPU packer: NVFP4 5-bit E4M3 rank-codebook (D<=32 direct rank, 33..64 5-bit rank delta)
    private static let regNaxPackNVFP4RankKernel = MLXFast.metalKernel(
        name: "inkling2_regnax_pack_nvfp4_rank",
        inputNames: ["src_w", "src_s", "rank_map", "prm"], outputNames: ["dst"],
        source: #"""
const uint E = prm[0], N = prm[1], K = prm[2], is_w13 = prm[3], direct = prm[4], n_chunks = K / 384u;
const uint ch = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
const uint nt = threadgroup_position_in_grid.y, e = threadgroup_position_in_grid.z, lane = thread_index_in_simdgroup;
if (ch >= n_chunks || nt >= (N >> 5u) || e >= E) return;
const uint n_base = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
const uint k_base = ((lane & 1u) * 4u) | (((lane >> 3u) & 1u) * 8u);
const uint k_slot = (lane & 1u) | (((lane >> 3u) & 1u) << 1u);
const device ushort* sw = reinterpret_cast<const device ushort*>(src_w);
device uint4* d4 = reinterpret_cast<device uint4*>(dst);
uint rows[4]; rnaxp::lane_rows(nt, n_base, is_w13, rows);
const ulong er0 = ulong(e) * N, ch_off = ((ulong(e) * (N >> 5u) + nt) * n_chunks + ch) * 416ul;
uint scw[4];
for (uint ni = 0u; ni < 4u; ++ni) {
    const ulong sr = (er0 + rows[ni]) * (K >> 4u) + ulong(ch * 24u);
    uint vals[6], lmn = 255u, lmx = 0u;
    for (uint r = 0u; r < 6u; ++r) {
        const uint v = uint(rank_map[src_s[sr + r * 4u + k_slot]]);
        vals[r] = v; lmn = min(lmn, v); lmx = max(lmx, v);
    }
    if (direct != 0u) {
        uint w = 0u;
        for (uint r = 0u; r < 6u; ++r) w |= (vals[r] & 31u) << (r * 5u);
        scw[ni] = w;
    } else {
        uint cmn = min(lmn, simd_shuffle_xor(lmn, 1u)); cmn = min(cmn, simd_shuffle_xor(cmn, 8u));
        uint cmx = max(lmx, simd_shuffle_xor(lmx, 1u)); cmx = max(cmx, simd_shuffle_xor(cmx, 8u));
        const bool fits = (cmx - cmn <= 31u) && (cmn < 255u);
        const uint base_u8 = fits ? cmn : 255u;
        uint w = ((base_u8 >> (k_slot * 2u)) & 3u) << 30u;
        if (fits) for (uint r = 0u; r < 6u; ++r) w |= ((vals[r] - base_u8) & 31u) << (r * 5u);
        scw[ni] = w;
    }
}
d4[ch_off + lane] = uint4(scw[0], scw[1], scw[2], scw[3]);
for (uint r = 0u; r < 6u; ++r) {
    uint ww[8];
    for (uint ki = 0u; ki < 4u; ++ki) {
        const ulong c = ulong((ch * 6u + r) * 64u + ki * 16u + k_base) >> 2u;
        uint w0v = uint(sw[(er0 + rows[0]) * (K >> 2u) + c]) | (uint(sw[(er0 + rows[1]) * (K >> 2u) + c]) << 16u);
        uint w1v = uint(sw[(er0 + rows[2]) * (K >> 2u) + c]) | (uint(sw[(er0 + rows[3]) * (K >> 2u) + c]) << 16u);
        if constexpr (BITREV) { w0v = rnaxp::pack_bitrev_u32(w0v); w1v = rnaxp::pack_bitrev_u32(w1v); }
        ww[ki * 2u + 0u] = w0v;
        ww[ki * 2u + 1u] = w1v;
    }
    const ulong wb = ch_off + 32ul + ulong(r) * 64ul;
    d4[wb + lane * 2u + 0u] = uint4(ww[0], ww[1], ww[2], ww[3]);
    d4[wb + lane * 2u + 1u] = uint4(ww[4], ww[5], ww[6], ww[7]);
}
"""#, header: regNaxPackHeader)

    private static let regNaxVerifyNVFP4RankKernel = MLXFast.metalKernel(
        name: "inkling2_regnax_verify_nvfp4_rank",
        inputNames: ["src_w", "src_s", "packed", "lut_byte", "prm"], outputNames: ["stats"],
        source: #"""
const uint E = prm[0], N = prm[1], K = prm[2], is_w13 = prm[3], direct = prm[4], n_chunks = K / 384u;
const uint ch = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
const uint nt = threadgroup_position_in_grid.y, e = threadgroup_position_in_grid.z, lane = thread_index_in_simdgroup;
if (ch >= n_chunks || nt >= (N >> 5u) || e >= E) return;
const uint n_base = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
const uint k_base = ((lane & 1u) * 4u) | (((lane >> 3u) & 1u) * 8u);
const uint k_slot = (lane & 1u) | (((lane >> 3u) & 1u) << 1u), sh_b = k_slot * 2u;
const device ushort* sw = reinterpret_cast<const device ushort*>(src_w);
const device uint4* pk4 = reinterpret_cast<const device uint4*>(packed);
uint rows[4]; rnaxp::lane_rows(nt, n_base, is_w13, rows);
const ulong er0 = ulong(e) * N, ch_off = ((ulong(e) * (N >> 5u) + nt) * n_chunks + ch) * 416ul;
const uint4 sc_pk = pk4[ch_off + lane];
uint ba[4] = { 0u, 0u, 0u, 0u };
if (direct == 0u) {
    const uint bp = ((sc_pk.x >> 30u) << sh_b) | (((sc_pk.y >> 30u) << sh_b) << 8u) |
                    (((sc_pk.z >> 30u) << sh_b) << 16u) | (((sc_pk.w >> 30u) << sh_b) << 24u);
    uint bases = bp | simd_shuffle_xor(bp, 1u); bases |= simd_shuffle_xor(bases, 8u);
    ba[0] = bases & 255u; ba[1] = (bases >> 8u) & 255u; ba[2] = (bases >> 16u) & 255u; ba[3] = bases >> 24u;
    if ((ba[0] == 255u || ba[1] == 255u || ba[2] == 255u || ba[3] == 255u) && k_slot == 0u)
        atomic_fetch_add_explicit((device atomic_uint*)(stats + 1), 1u, memory_order_relaxed);
}
const uint pa[4] = { sc_pk.x, sc_pk.y, sc_pk.z, sc_pk.w };
uint err = 0u;
for (uint r = 0u; r < 6u; ++r) {
    const uint kt = ch * 6u + r;
    for (uint ni = 0u; ni < 4u; ++ni) {
        const uint es = uint(src_s[(er0 + rows[ni]) * (K >> 4u) + ulong(kt * 4u + k_slot)]);
        if (direct != 0u || ba[ni] < 255u) {
            const uint rk = ba[ni] + ((pa[ni] >> (r * 5u)) & 31u);
            if (rk >= 64u || uint(lut_byte[rk]) != es) ++err;
        }
    }
    const ulong wb = ch_off + 32ul + ulong(r) * 64ul;
    const uint4 w0 = pk4[wb + lane * 2u + 0u], w1 = pk4[wb + lane * 2u + 1u];
    const uint ww[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
    for (uint ki = 0u; ki < 4u; ++ki) {
        const ulong c = ulong(kt * 64u + ki * 16u + k_base) >> 2u;
        uint e0 = uint(sw[(er0 + rows[0]) * (K >> 2u) + c]) | (uint(sw[(er0 + rows[1]) * (K >> 2u) + c]) << 16u);
        uint e1 = uint(sw[(er0 + rows[2]) * (K >> 2u) + c]) | (uint(sw[(er0 + rows[3]) * (K >> 2u) + c]) << 16u);
        if constexpr (BITREV) { e0 = rnaxp::pack_bitrev_u32(e0); e1 = rnaxp::pack_bitrev_u32(e1); }
        if (ww[ki * 2u + 0u] != e0 || ww[ki * 2u + 1u] != e1) ++err;
    }
}
if (err != 0u) atomic_fetch_add_explicit((device atomic_uint*)stats, err, memory_order_relaxed);
"""#, header: regNaxPackHeader)

    // One 32-column tile per SIMD group, up to five gate/up or six down row groups.
    private static let wideStripKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_widestrips_nv",
        inputNames: ["x", "tiles", "order", "chunks", "scaleTiles", "gs", "caps"],
        outputNames: ["out"],
        source: #"""
int item0 = int(GRIDXY ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x);
uint xblk = GRIDXY ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
if constexpr (BAND_16) {
    const uint start = threadgroup_position_in_grid.y & ~15u;
    const uint width = min(16u, threadgroups_per_grid.y - start);
    const uint index = (threadgroup_position_in_grid.y - start) * threadgroups_per_grid.x + threadgroup_position_in_grid.x;
    item0 = int(start + index % width);
    xblk = index / width;
} else if constexpr (COL_BAND > 1 && !GRIDXY) {
    const uint b0 = (threadgroup_position_in_grid.y / uint(COL_BAND)) * uint(COL_BAND);
    const uint width = min(uint(COL_BAND), threadgroups_per_grid.y - b0);
    const uint index = (threadgroup_position_in_grid.y - b0) * threadgroups_per_grid.x + threadgroup_position_in_grid.x;
    xblk = b0 + index % width;
    item0 = int(index / width);
}
const uint lane = thread_index_in_simdgroup;
const uint sgid = simdgroup_index_in_threadgroup;
const uint group = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
const int item = item0;
const device int4* jobs = reinterpret_cast<const device int4*>(tiles);
{
    const int4 job = jobs[item];
    if (job.x < 0) return;
    uint start = uint(job.y), count = uint(job.z);
    const uint expert = uint(job.x);
    const uint nt = xblk * 4u + sgid;
    // The fixed 80-row plan is shared. Down already has consecutive
    // activations, so fold a final 1..16 row descriptor into the preceding
    // sweep. Every other descriptor is independent.
    if constexpr (!UP) {
        const int limit = int(tiles_shape[0]) >> 2;
        if (count == 80u && item + 1 < limit) {
            const int4 tail = jobs[item + 1];
            if (tail.x == job.x && tail.y == job.y + 80 && tail.z > 0 && tail.z <= 16)
                count += uint(tail.z);
        } else if (count <= 16u && item > 0) {
            const int4 prev = jobs[item - 1];
            if (prev.x == job.x && prev.y + 80 == job.y && prev.z == 80) return;
        }
    }
    const uint end = start + count;
    const float inv = (gs[expert] / 2688.0f) * 128.0f;
    constexpr uint STEPS = uint(K / 16);
    const uint id = expert * (N / 32u) + nt;
    const device uint2* tile = reinterpret_cast<const device uint2*>(chunks)
        + id * (STEPS / 24u * 832u) + lane * 4u;
    const device uint* sc0 = scaleTiles + id * STEPS * 8u + group;
    if constexpr (UP) {
        // Only the first descriptor initializes the 16 trailing rows.
        // Clipped stores below write exclusively to the live region.
        if (item == 0) {
            device uint4* tail = reinterpret_cast<device uint4*>(out)
                + uint(order_shape[0]) * uint(N / 16);
            tail[(lane >> 1u) * uint(N / 16) + nt * 2u + (lane & 1u)] = uint4(0u);
        }
    }
    auto run_shape = [&](auto rows_tag) __attribute__((always_inline)) {
        constexpr int R = decltype(rows_tag)::value;
        constexpr auto desc = rnax::matmul2d_descriptor(
            16, 32, 16, false, true, true, rnax::matmul2d_descriptor::mode::multiply_accumulate);
        rnax::matmul2d<desc, metal::execution_simdgroup> op;
        auto a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto w = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        using A = rnax::strip_as_t<decltype(a)>;
        using W = rnax::strip_as_t<decltype(w)>;
        auto c0 = op.template get_destination_cooperative_tensor<A, W, float>();
        auto c1 = op.template get_destination_cooperative_tensor<A, W, float>();
        auto c2 = op.template get_destination_cooperative_tensor<A, W, float>();
        auto c3 = op.template get_destination_cooperative_tensor<A, W, float>();
        auto c4 = op.template get_destination_cooperative_tensor<A, W, float>();
        auto c5 = op.template get_destination_cooperative_tensor<A, W, float>();
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < c0.get_capacity(); ++j) {
            if (c0.is_valid_element(j)) {
                if constexpr (R >= 1) c0[j] = 0.0f;
                if constexpr (R >= 2) c1[j] = 0.0f;
                if constexpr (R >= 3) c2[j] = 0.0f;
                if constexpr (R >= 4) c3[j] = 0.0f;
                if constexpr (R >= 5) c4[j] = 0.0f;
                if constexpr (R >= 6) c5[j] = 0.0f;
            }
        }
        const auto lo = a.get_multidimensional_index(ushort(0));
        const auto hi = a.get_multidimensional_index(ushort(4));
        const device bfloat* ax = UP ? x : x + (start + uint(lo[1])) * uint(K) + uint(lo[0]);
        const int offset = (int(hi[1]) - int(lo[1])) * K + int(hi[0]) - int(lo[0]);
        auto read_pair = [&](uint col) __attribute__((always_inline)) {
            rnax::load_a4<0u>(a, ax + col, 0u);
            rnax::load_a4<4u>(a, ax + col + offset, 0u);
        };
        const uint p0 = UP && R > 0 ? rnax::a_group_off<0u, UP>(a, order, start+0u, end, uint(K), uint(TOPK)) : 0u;
        const uint p1 = UP && R > 0 ? rnax::a_group_off<4u, UP>(a, order, start+0u, end, uint(K), uint(TOPK)) : 0u;
        const uint p2 = UP && R > 1 ? rnax::a_group_off<0u, UP>(a, order, start+16u, end, uint(K), uint(TOPK)) : 0u;
        const uint p3 = UP && R > 1 ? rnax::a_group_off<4u, UP>(a, order, start+16u, end, uint(K), uint(TOPK)) : 0u;
        const uint p4 = UP && R > 2 ? rnax::a_group_off<0u, UP>(a, order, start+32u, end, uint(K), uint(TOPK)) : 0u;
        const uint p5 = UP && R > 2 ? rnax::a_group_off<4u, UP>(a, order, start+32u, end, uint(K), uint(TOPK)) : 0u;
        const uint p6 = UP && R > 3 ? rnax::a_group_off<0u, UP>(a, order, start+48u, end, uint(K), uint(TOPK)) : 0u;
        const uint p7 = UP && R > 3 ? rnax::a_group_off<4u, UP>(a, order, start+48u, end, uint(K), uint(TOPK)) : 0u;
        const uint p8 = UP && R > 4 ? rnax::a_group_off<0u, UP>(a, order, start+64u, end, uint(K), uint(TOPK)) : 0u;
        const uint p9 = UP && R > 4 ? rnax::a_group_off<4u, UP>(a, order, start+64u, end, uint(K), uint(TOPK)) : 0u;
        auto issue = [&](uint k, uint2 ww) __attribute__((always_inline)) {
            const uint sc = sc0[k * 8u];
            rnax::dec_w_bitf8_narrow<true, true>(rnax::hw_e4m3x4_h128(as_type<uchar4>(sc)), ww.x, ww.y, 0u, w);
            if constexpr (R >= 1) {
                if constexpr (UP) rnax::load_act_bk16<16>(a, x + k*16u, p0, p1, 0u, 0u);
                else read_pair(k*16u + 0u*K);
                op.run(a, w, c0);
            }
            if constexpr (R >= 2) {
                if constexpr (UP) rnax::load_act_bk16<16>(a, x + k*16u, p2, p3, 0u, 0u);
                else read_pair(k*16u + 16u*K);
                op.run(a, w, c1);
            }
            if constexpr (R >= 3) {
                if constexpr (UP) rnax::load_act_bk16<16>(a, x + k*16u, p4, p5, 0u, 0u);
                else read_pair(k*16u + 32u*K);
                op.run(a, w, c2);
            }
            if constexpr (R >= 4) {
                if constexpr (UP) rnax::load_act_bk16<16>(a, x + k*16u, p6, p7, 0u, 0u);
                else read_pair(k*16u + 48u*K);
                op.run(a, w, c3);
            }
            if constexpr (R >= 5) {
                if constexpr (UP) rnax::load_act_bk16<16>(a, x + k*16u, p8, p9, 0u, 0u);
                else read_pair(k*16u + 64u*K);
                op.run(a, w, c4);
            }
            if constexpr (R >= 6) {
                read_pair(k*16u + 80u*K);
                op.run(a, w, c5);
            }
        };
        if constexpr (R <= 3) {
            #pragma clang loop unroll(disable)
            for (uint k = 0u; k < STEPS; k += 2u) {
                const uint4 words = reinterpret_cast<const device uint4*>(tile)
                    [(k >> 2u) * 64u + 32u * (k / 24u + 1u) + ((k >> 1u) & 1u)];
                issue(k, words.xy);
                issue(k + 1u, words.zw);
            }
        } else {
            #pragma clang loop unroll(disable)
            for (uint k = 0u; k < STEPS; ++k) {
                const uint2 ww = tile[(k >> 2u) * 128u + 64u * (k / 24u + 1u) + (k & 3u)];
                issue(k, ww);
            }
        }
        if constexpr (R >= 1) rnax::store_ct<UP, UP, true, N>(c0, start + 0u, start, end, 1u, nt, inv, caps, out);
        if constexpr (R >= 2) rnax::store_ct<UP, UP, true, N>(c1, start + 16u, start, end, 1u, nt, inv, caps, out);
        if constexpr (R >= 3) rnax::store_ct<UP, UP, true, N>(c2, start + 32u, start, end, 1u, nt, inv, caps, out);
        if constexpr (R >= 4) rnax::store_ct<UP, UP, true, N>(c3, start + 48u, start, end, 1u, nt, inv, caps, out);
        if constexpr (R >= 5) rnax::store_ct<UP, UP, true, N>(c4, start + 64u, start, end, 1u, nt, inv, caps, out);
        if constexpr (R >= 6) rnax::store_ct<UP, UP, true, N>(c5, start + 80u, start, end, 1u, nt, inv, caps, out);
    };
    if (count <= 16u) run_shape(metal::integral_constant<int, 1>{});
    else if (count <= 32u) run_shape(metal::integral_constant<int, 2>{});
    else if (count <= 48u) run_shape(metal::integral_constant<int, 3>{});
    else if (count <= 64u) run_shape(metal::integral_constant<int, 4>{});
    else if (count <= 80u) run_shape(metal::integral_constant<int, 5>{});
    else if constexpr (!UP) run_shape(metal::integral_constant<int, 6>{});
}
"""#, header: activationHeader + "\n" + regNaxHeader)

    /// Shared threadgroup grid/traversal preamble for split-occupancy `wideStrip` kernels.
    private static func wideStripGridPreamble(hot: Bool) -> String {
        let tailOrDone = hot
            ? "if (item0 == 0 && xblk == 0u && sgid == 0u && lane == 0u) done[0] = 0u;"
            : """
if constexpr (UP) {
    if (item0 == 0) {
        device uint4* tail = reinterpret_cast<device uint4*>(out)
            + size_t(order_shape[0]) * uint(N / 16);
        tail[(lane >> 1u) * uint(N / 16) + nt * 2u + (lane & 1u)] = uint4(0u);
    }
}
"""
        return """
int item0 = int(GRIDXY ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x);
uint xblk = GRIDXY ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
if constexpr (BAND_16) {
    const uint start = threadgroup_position_in_grid.y & ~15u;
    const uint width = min(16u, threadgroups_per_grid.y - start);
    const uint index = (threadgroup_position_in_grid.y - start) * threadgroups_per_grid.x + threadgroup_position_in_grid.x;
    item0 = int(start + index % width);
    xblk = index / width;
} else if constexpr (COL_BAND > 1 && !GRIDXY) {
    const uint b0 = (threadgroup_position_in_grid.y / uint(COL_BAND)) * uint(COL_BAND);
    const uint width = min(uint(COL_BAND), threadgroups_per_grid.y - b0);
    const uint index = (threadgroup_position_in_grid.y - b0) * threadgroups_per_grid.x + threadgroup_position_in_grid.x;
    xblk = b0 + index % width;
    item0 = int(index / width);
}
const uint lane = thread_index_in_simdgroup;
const uint sgid = simdgroup_index_in_threadgroup;
const uint nt = xblk * 4u + sgid;
\(tailOrDone)
const int4 job = reinterpret_cast<const device int4*>(tiles)[item0];
if (job.x < 0) return;
const uint expert = uint(job.x);
const uint start = uint(job.y), count = uint(job.z), end = start + count;
"""
    }

    private static func wideStripCleanDispatch(isMx: Bool) -> String {
        isMx
            ? """
        if constexpr (ALL_FIT) {
            run_chunks(metal::integral_constant<bool, true>{});
        } else if constexpr (CLEAN_HINT) {
            if (__builtin_expect(tile_clean, 1)) run_chunks(metal::integral_constant<bool, true>{});
            else run_chunks(metal::integral_constant<bool, false>{});
        } else {
            run_chunks(metal::integral_constant<bool, false>{});
        }
"""
            : """
        if constexpr (CLEAN_HINT) {
            if (__builtin_expect(tile_clean, 1)) run_chunks(metal::integral_constant<bool, true>{});
            else run_chunks(metal::integral_constant<bool, false>{});
        } else {
            run_chunks(metal::integral_constant<bool, false>{});
        }
"""
    }

    private static func wideStripKernelWrap(hot: Bool, isMx: Bool, source: String) -> MLXFast.MLXFastKernel {
        let baseInputs = isMx
            ? ["x", "tiles", "order", "chunks", "raw_s", "hint", "caps"]
            : ["x", "tiles", "order", "chunks", "raw_s", "gs", "caps"]
        let kname = isMx
            ? (hot ? "inkling2_prefill_widestrip_mx_hot" : "inkling2_prefill_widestrip_mx_narrow")
            : (hot ? "inkling2_prefill_widestrip_v2_hot" : "inkling2_prefill_widestrip_v2_narrow")
        return MLXFast.metalKernel(
            name: kname,
            inputNames: hot ? baseInputs + ["out"] : baseInputs,
            outputNames: hot ? ["done"] : ["out"],
            source: source,
            header: activationHeader + "\n" + regNaxHeader,
            mutableInputs: hot ? ["out"] : [])
    }

    /// Zero-spill double-buffered `wideStrip` generator (`a0`/`a1` ping-pong, `hot` capped at `R=4`,
    /// restored `w_cur`/`sc_cur` prefetch in both `narrow` and `hot`, shared 32-lane `tg_o` + `tg_job`).
    private static func makeWideStripDbufKernel(hot: Bool, isMx: Bool) -> MLXFast.MLXFastKernel {
        let maxR = hot ? 4 : 3
        let gridPreamble = wideStripGridPreamble(hot: hot)
        let tgUpFill = (0 ..< maxR).map { i in
            let cond = i > 0 ? "if constexpr (R >= \(i + 1)) " : ""
            return "                \(cond){ tg_o[\(2 * i)u * 32u + lane] = rnax::a_group_off<0u, true>(a0, order, start + \(16 * i)u, end, uint(K), uint(TOPK)); tg_o[\(2 * i + 1)u * 32u + lane] = rnax::a_group_off<4u, true>(a0, order, start + \(16 * i)u, end, uint(K), uint(TOPK)); }"
        }.joined(separator: "\n")
        let tgDnFill = (0 ..< maxR).map { i in
            let cond = i > 0 ? "if constexpr (R >= \(i + 1)) " : ""
            return "                \(cond){ tg_o[\(2 * i)u * 32u + lane] = o0 + \(16 * i)u * uint(K); tg_o[\(2 * i + 1)u * 32u + lane] = o1 + \(16 * i)u * uint(K); }"
        }.joined(separator: "\n")
        let accDecls = (0 ..< maxR).map { i in
            "            auto c\(i) = op.template get_destination_cooperative_tensor<A, W, float>();"
        }.joined(separator: "\n")
        let initLines = (0 ..< maxR).map { i in
            i == 0 ? "                    c0[j] = 0.0f;" : "                    if constexpr (R >= \(i + 1)) c\(i)[j] = 0.0f;"
        }.joined(separator: "\n")
        var mmaLines = [
            "                        rnax::load_act_bk16<16>(a0, ax_p, tg_o[0u * 32u + lane], tg_o[1u * 32u + lane], 0u, 0u);"
        ]
        for i in 0 ..< maxR {
            let cur = "a\(i & 1)", nxt = "a\((i + 1) & 1)"
            if i + 1 < maxR {
                mmaLines.append("                        if constexpr (R >= \(i + 2)) { rnax::load_act_bk16<16>(\(nxt), ax_p, tg_o[\(2 * (i + 1))u * 32u + lane], tg_o[\(2 * (i + 1) + 1)u * 32u + lane], 0u, 0u); }")
            }
            mmaLines.append(i == 0 ? "                        op.run(\(cur), w, c0);" : "                        if constexpr (R >= \(i + 1)) op.run(\(cur), w, c\(i));")
        }
        let mmaRows = mmaLines.joined(separator: "\n")
        let invDecl = isMx ? "" : "            const float inv = (gs[jb2.x] / 2688.0f) * 128.0f;\n"
        let useInv = isMx ? "false" : "true"
        let invVal = isMx ? "1.0f" : "inv"
        let stores = (0 ..< maxR).map { i in
            let pfx = (i == 0 || hot) ? "            " : "            if constexpr (R >= \(i + 1)) "
            return "\(pfx)rnax::store_ct<UP, UP, \(useInv), N>(c\(i), start2 + \(16 * i)u, start2, end2, 1u, nt2, \(invVal), caps, out);"
        }.joined(separator: "\n")
        let chunkMeta = isMx
            ? """
constexpr uint N_CHUNKS = uint(K / 288);
const ulong nt_ch_base = (ulong(expert) * uint(N >> 5) + nt) * N_CHUNKS;
bool tile_clean = false;
if constexpr (!ALL_FIT && CLEAN_HINT) {
    constexpr uint HINT_W = (uint(N >> 5) + 31u) >> 5u;
    tile_clean = ((hint[expert * HINT_W + (nt >> 5u)] >> (nt & 31u)) & 1u) == 0u;
}
(void)tile_clean;
const device uint4* chunk_buf = reinterpret_cast<const device uint4*>(chunks) + nt_ch_base * 584ul;
"""
            : """
constexpr uint N_CHUNKS = uint(K / 384);
const ulong nt_ch_base = (ulong(expert) * uint(N >> 5) + nt) * N_CHUNKS;
bool tile_clean = false;
if constexpr (CLEAN_HINT) {
    constexpr uint HINT_W = (uint(N >> 5) + 31u) >> 5u;
    tile_clean = ((rnax::load_hint_u32(gs, uint(E) + expert * HINT_W + (nt >> 5u)) >> (nt & 31u)) & 1u) == 0u;
}
(void)tile_clean;
const device uint4* chunk_buf = reinterpret_cast<const device uint4*>(chunks) + nt_ch_base * 416ul;
"""
        let chunkLoop = isMx
            ? """
            uint sc_cur = reinterpret_cast<const device uint*>(ch_p)[lane];
            uint4 w0_cur = ch_p[8u + lane * 2u + 0u];
            uint4 w1_cur = ch_p[8u + lane * 2u + 1u];
            #pragma clang loop unroll(disable)
            for (uint ch = 0u; ch < N_CHUNKS; ++ch) {
                const uint bcode = sc_cur >> 27u, sbase = 96u + bcode;
                #pragma clang loop unroll(disable)
                for (uint r = 0u; r < 9u; ++r) {
                    uint e_u8 = sbase + (sc_cur & 7u);
                    sc_cur >>= 3u;
                    if constexpr (!CLEAN) {
                        if (__builtin_expect(bcode >= 31u, 0)) {
                            const uint4 jb = tg_job;
                            const uint nt_d = jb.w * 4u + sgid;
                            const uint n_base = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
                            const uint k_slot = (lane & 1u) | (((lane >> 3u) & 1u) << 1u);
                            const uint row_idx = UP
                                ? (((nt_d * 16u + n_base + ((k_slot & 1u) << 3)) << 1) | (k_slot >> 1))
                                : (nt_d * 32u + n_base + (k_slot << 3));
                            e_u8 = uint(raw_s[(jb.x * uint(N) + row_idx) * uint(K >> 5) + (ch * 9u + r)]);
                        }
                    }
                    const bool hi_y = ((lane & 8u) != 0u), hi_1 = ((lane & 1u) != 0u);
                    const ushort sm = ushort(e_u8 << 7u), sx8 = simd_shuffle_xor(sm, 8u);
                    const ushort s01a = hi_y ? sx8 : sm, s23a = hi_y ? sm : sx8;
                    const ushort s01b = simd_shuffle_xor(s01a, 1u), s23b = simd_shuffle_xor(s23a, 1u);
                    const bfloat bsc0 = as_type<bfloat>(hi_1 ? s01b : s01a), bsc1 = as_type<bfloat>(hi_1 ? s01a : s01b);
                    const bfloat bsc2 = as_type<bfloat>(hi_1 ? s23b : s23a), bsc3 = as_type<bfloat>(hi_1 ? s23a : s23b);
                    #pragma clang loop unroll(disable)
                    for (uint s = 0u; s < 2u; ++s) {
                        const vec<bfloat, 4> d0 = rnax::hw_e4m3x4_bf(as_type<uchar4>((s == 0u) ? w0_cur.x : w0_cur.y)) * bsc0;
                        const vec<bfloat, 4> d1 = rnax::hw_e4m3x4_bf(as_type<uchar4>((s == 0u) ? w0_cur.z : w0_cur.w)) * bsc1;
                        const vec<bfloat, 4> d2 = rnax::hw_e4m3x4_bf(as_type<uchar4>((s == 0u) ? w1_cur.x : w1_cur.y)) * bsc2;
                        const vec<bfloat, 4> d3 = rnax::hw_e4m3x4_bf(as_type<uchar4>((s == 0u) ? w1_cur.z : w1_cur.w)) * bsc3;
                        #pragma clang loop unroll(full)
                        for (int j = 0; j < 4; ++j) {
                            w[j] = d0[j]; w[4 + j] = d1[j]; w[8 + j] = d2[j]; w[12 + j] = d3[j];
                        }
                        if (s == 1u) {
                            if (r + 1u < 9u) {
                                const device uint4* wpn = ch_p + 8u + (r + 1u) * 64u;
                                w0_cur = wpn[lane * 2u + 0u];
                                w1_cur = wpn[lane * 2u + 1u];
                            } else if (ch + 1u < N_CHUNKS) {
                                sc_cur = reinterpret_cast<const device uint*>(ch_p + 584u)[lane];
                                w0_cur = ch_p[584u + 8u + lane * 2u + 0u];
                                w1_cur = ch_p[584u + 8u + lane * 2u + 1u];
                            }
                        }
\(mmaRows)
                        ax_p += 16u;
                    }
                }
                ch_p += 584u;
            }
"""
            : """
            uint4 sc_cur = ch_p[lane];
            uint4 w_cur = ch_p[32u + lane * 2u];
            #pragma clang loop unroll(disable)
            for (uint ch = 0u; ch < N_CHUNKS; ++ch) {
                const uchar4 bits = uchar4(sc_cur >> 30u);
                const uint sh_b = ((lane & 1u) | (((lane >> 3u) & 1u) << 1u)) * 2u;
                const uint bp = as_type<uint>(bits) << sh_b;
                uint bases = bp | simd_shuffle_xor(bp, 1u);
                bases |= simd_shuffle_xor(bases, 8u);
                const uchar4 b_u4 = as_type<uchar4>(bases);
                bool any_raw = false;
                if constexpr (!CLEAN) {
                    any_raw = (b_u4.x == 255u || b_u4.y == 255u || b_u4.z == 255u || b_u4.w == 255u);
                }
                #pragma clang loop unroll(disable)
                for (uint r = 0u; r < 6u; ++r) {
                    uchar4 s_u4 = b_u4 + uchar4(sc_cur & 31u);
                    sc_cur >>= 5u;
                    if constexpr (!CLEAN) {
                        if (__builtin_expect(any_raw, 0)) {
                            const uint4 jb = tg_job;
                            const uint nt_d = jb.w * 4u + sgid;
                            const uint nb = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
                            const uint ks = (lane & 1u) | (((lane >> 3u) & 1u) << 1u);
                            const uint er0 = jb.x * uint(N), bpr = uint(K >> 4), col = (ch * 6u + r) * 4u + ks;
                            if constexpr (UP) {
                                const uint g0 = nt_d * 16u + nb;
                                if (b_u4.x == 255u) s_u4.x = raw_s[(er0 + g0 * 2u) * bpr + col];
                                if (b_u4.y == 255u) s_u4.y = raw_s[(er0 + (g0 + 8u) * 2u) * bpr + col];
                                if (b_u4.z == 255u) s_u4.z = raw_s[(er0 + g0 * 2u + 1u) * bpr + col];
                                if (b_u4.w == 255u) s_u4.w = raw_s[(er0 + (g0 + 8u) * 2u + 1u) * bpr + col];
                            } else {
                                const uint r0 = nt_d * 32u + nb;
                                if (b_u4.x == 255u) s_u4.x = raw_s[(er0 + r0) * bpr + col];
                                if (b_u4.y == 255u) s_u4.y = raw_s[(er0 + r0 + 8u) * bpr + col];
                                if (b_u4.z == 255u) s_u4.z = raw_s[(er0 + r0 + 16u) * bpr + col];
                                if (b_u4.w == 255u) s_u4.w = raw_s[(er0 + r0 + 24u) * bpr + col];
                            }
                        }
                    }
                    const uint2 sc_self = as_type<uint2>(rnax::hw_e4m3x4_h128(s_u4));
                    const device uint4* wp = ch_p + 32u + r * 64u;
                    #pragma clang loop unroll(disable)
                    for (uint s = 0u; s < 4u; ++s) {
                        const bool odd = (s & 1u) != 0u;
                        const bool hi_y = ((lane & 8u) != 0u), hi_1 = ((lane & 1u) != 0u);
                        const uint2 sc_x8 = simd_shuffle_xor(sc_self, 8u);
                        const uint2 sa = (hi_y != (s >= 2u)) ? sc_x8 : sc_self;
                        const uint2 sb = simd_shuffle_xor(sa, 1u);
                        rnax::dec_w_bitf8_narrow<true, true, true>(
                            as_type<half4>((hi_1 != odd) ? sb : sa),
                            odd ? w_cur.z : w_cur.x, odd ? w_cur.w : w_cur.y, 0u, w);
                        if (s == 1u) {
                            w_cur = wp[lane * 2u + 1u];
                        } else if (s == 3u) {
                            if (r + 1u < 6u) {
                                w_cur = wp[64u + lane * 2u];
                            } else if (ch + 1u < N_CHUNKS) {
                                sc_cur = ch_p[416u + lane];
                                w_cur = ch_p[416u + 32u + lane * 2u];
                            }
                        }
\(mmaRows)
                        ax_p += 16u;
                    }
                }
                ch_p += 416u;
            }
"""
        let cleanDispatch = wideStripCleanDispatch(isMx: isMx)
        let shapeDispatch = hot
            ? "    run_shape(metal::integral_constant<int, 4>{});"
            : """
    if (count <= 16u) run_shape(metal::integral_constant<int, 1>{});
    else if (count <= 32u) run_shape(metal::integral_constant<int, 2>{});
    else run_shape(metal::integral_constant<int, 3>{});
"""
        return wideStripKernelWrap(
            hot: hot, isMx: isMx,
            source: #"""
threadgroup uint tg_o[\#(2 * maxR * 32)];
threadgroup uint4 tg_job;
\#(gridPreamble)\#(chunkMeta)const device bfloat* ax_base = UP ? x : x + size_t(start) * uint(K);
{
    constexpr auto desc = rnax::matmul2d_descriptor(
        16, 32, 16, false, true, true, rnax::matmul2d_descriptor::mode::multiply_accumulate);
    rnax::matmul2d<desc, metal::execution_simdgroup> op;
    auto a0 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto a1 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto w = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using A = rnax::strip_as_t<decltype(a0)>;
    using W = rnax::strip_as_t<decltype(w)>;
    auto run_shape = [&](auto rows_tag) __attribute__((always_inline)) {
        constexpr int R = decltype(rows_tag)::value;
        if (sgid == 0u) {
            if (lane == 0u) tg_job = uint4(expert, start, count, xblk);
            if constexpr (UP) {
\#(tgUpFill)
            } else {
                const auto lo = a0.get_multidimensional_index(ushort(0));
                const auto hi = a0.get_multidimensional_index(ushort(4));
                const uint o0 = uint(lo[1]) * uint(K) + uint(lo[0]);
                const uint o1 = uint(hi[1]) * uint(K) + uint(hi[0]);
\#(tgDnFill)
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto run_chunks = [&](auto clean_tag) __attribute__((always_inline)) {
            constexpr bool CLEAN = decltype(clean_tag)::value;
\#(accDecls)
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < c0.get_capacity(); ++j) {
                if (c0.is_valid_element(j)) {
\#(initLines)
                }
            }
            const device uint4* ch_p = chunk_buf;
            const device bfloat* ax_p = ax_base;
\#(chunkLoop)            const uint4 jb2 = tg_job;
            const uint start2 = jb2.y, end2 = start2 + jb2.z, nt2 = jb2.w * 4u + sgid;
\#(invDecl)\#(stores)
        };
\#(cleanDispatch)    };
\#(shapeDispatch)}
"""#)
    }

    /// Legacy single-buffered `wideStrip` generator (`DARKBLOOM_INKLING2_PF_WIDE_DBUF=0` A/B fallback).
    private static func makeWideStripLegacyKernel(hot: Bool, isMx: Bool) -> MLXFast.MLXFastKernel {
        let gridPreamble = wideStripGridPreamble(hot: hot)
        let accN = hot ? 5 : 3
        let accDecls = (0 ..< accN).map {
            "    auto c\($0) = op.template get_destination_cooperative_tensor<A, W, float>();"
        }.joined(separator: "\n") + "\n"
        let initAcc = hot
            ? """
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < c0.get_capacity(); ++j) {
            if (c0.is_valid_element(j)) {
                c0[j] = 0.0f; c1[j] = 0.0f; c2[j] = 0.0f; c3[j] = 0.0f;
                if constexpr (R >= 5) c4[j] = 0.0f;
                if constexpr (R >= 6) c5_ref[j] = 0.0f;
            }
        }
"""
            : """
        (void)c5_ref;
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < c0.get_capacity(); ++j) {
            if (c0.is_valid_element(j)) {
                c0[j] = 0.0f;
                if constexpr (R >= 2) c1[j] = 0.0f;
                if constexpr (R >= 3) c2[j] = 0.0f;
            }
        }
"""
        let pDecls = (0 ..< accN).map { i in
            let cond = (hot ? (i >= 4 ? "(UP && R >= \(i + 1))" : "UP") : (i > 0 ? "(UP && R >= \(i + 1))" : "UP"))
            return """
        const uint p\(2 * i) = \(cond) ? rnax::a_group_off<0u, UP>(a, order, start + \(16 * i)u, end, uint(K), uint(TOPK)) : 0u;
        const uint p\(2 * i + 1) = \(cond) ? rnax::a_group_off<4u, UP>(a, order, start + \(16 * i)u, end, uint(K), uint(TOPK)) : 0u;
"""
        }.joined(separator: "\n") + "\n"
        let issueRows = hot
            ? """
            if constexpr (UP) rnax::load_act_bk16<16>(a, x + k_col, p0, p1, 0u, 0u);
            else read_pair(k_col + 0u * uint(K));
            op.run(a, w, c0);
            if constexpr (UP) rnax::load_act_bk16<16>(a, x + k_col, p2, p3, 0u, 0u);
            else read_pair(k_col + 16u * uint(K));
            op.run(a, w, c1);
            if constexpr (UP) rnax::load_act_bk16<16>(a, x + k_col, p4, p5, 0u, 0u);
            else read_pair(k_col + 32u * uint(K));
            op.run(a, w, c2);
            if constexpr (UP) rnax::load_act_bk16<16>(a, x + k_col, p6, p7, 0u, 0u);
            else read_pair(k_col + 48u * uint(K));
            op.run(a, w, c3);
            if constexpr (R >= 5) {
                if constexpr (UP) rnax::load_act_bk16<16>(a, x + k_col, p8, p9, 0u, 0u);
                else read_pair(k_col + 64u * uint(K));
                op.run(a, w, c4);
            }
            if constexpr (R >= 6) {
                read_pair(k_col + 80u * uint(K));
                op.run(a, w, c5_ref);
            }
"""
            : """
            if constexpr (UP) rnax::load_act_bk16<16>(a, x + k_col, p0, p1, 0u, 0u);
            else read_pair(k_col + 0u * uint(K));
            op.run(a, w, c0);
            if constexpr (R >= 2) {
                if constexpr (UP) rnax::load_act_bk16<16>(a, x + k_col, p2, p3, 0u, 0u);
                else read_pair(k_col + 16u * uint(K));
                op.run(a, w, c1);
            }
            if constexpr (R >= 3) {
                if constexpr (UP) rnax::load_act_bk16<16>(a, x + k_col, p4, p5, 0u, 0u);
                else read_pair(k_col + 32u * uint(K));
                op.run(a, w, c2);
            }
"""
        let useInv = isMx ? "false" : "true"
        let invVal = isMx ? "1.0f" : "inv"
        let dispatchAndStore = hot
            ? """
    int dummy_c5 = 0;
    if constexpr (UP) {
        if (count <= 64u) run_shape(metal::integral_constant<int, 4>{}, dummy_c5);
        else run_shape(metal::integral_constant<int, 5>{}, dummy_c5);
    } else {
        if (count <= 64u) run_shape(metal::integral_constant<int, 4>{}, dummy_c5);
        else if (count <= 80u) run_shape(metal::integral_constant<int, 5>{}, dummy_c5);
        else {
            auto c5 = op.template get_destination_cooperative_tensor<A, W, float>();
            run_shape(metal::integral_constant<int, 6>{}, c5);
            rnax::store_ct<UP, UP, \(useInv), N>(c5, start + 80u, start, end, 1u, nt, \(invVal), caps, out);
        }
    }
    rnax::store_ct<UP, UP, \(useInv), N>(c0, start + 0u, start, end, 1u, nt, \(invVal), caps, out);
    rnax::store_ct<UP, UP, \(useInv), N>(c1, start + 16u, start, end, 1u, nt, \(invVal), caps, out);
    rnax::store_ct<UP, UP, \(useInv), N>(c2, start + 32u, start, end, 1u, nt, \(invVal), caps, out);
    rnax::store_ct<UP, UP, \(useInv), N>(c3, start + 48u, start, end, 1u, nt, \(invVal), caps, out);
    if (count > 64u) rnax::store_ct<UP, UP, \(useInv), N>(c4, start + 64u, start, end, 1u, nt, \(invVal), caps, out);
"""
            : """
    int dummy_c5 = 0;
    if (count <= 16u) run_shape(metal::integral_constant<int, 1>{}, dummy_c5);
    else if (count <= 32u) run_shape(metal::integral_constant<int, 2>{}, dummy_c5);
    else run_shape(metal::integral_constant<int, 3>{}, dummy_c5);
    rnax::store_ct<UP, UP, \(useInv), N>(c0, start + 0u, start, end, 1u, nt, \(invVal), caps, out);
    if (count > 16u) rnax::store_ct<UP, UP, \(useInv), N>(c1, start + 16u, start, end, 1u, nt, \(invVal), caps, out);
    if (count > 32u) rnax::store_ct<UP, UP, \(useInv), N>(c2, start + 32u, start, end, 1u, nt, \(invVal), caps, out);
"""
        let meta = isMx
            ? """
const bool hi_y = (((lane >> 3u) & 1u) != 0u), hi_1 = ((lane & 1u) != 0u);
constexpr uint N_CHUNKS = uint(K / 288);
const ulong nt_ch_base = (ulong(expert) * uint(N >> 5) + nt) * N_CHUNKS;
bool tile_clean = false;
if constexpr (!ALL_FIT && CLEAN_HINT) {
    constexpr uint HINT_W = (uint(N >> 5) + 31u) >> 5u;
    tile_clean = ((hint[expert * HINT_W + (nt >> 5u)] >> (nt & 31u)) & 1u) == 0u;
}
(void)tile_clean;
"""
            : """
const bool hi_y = (((lane >> 3u) & 1u) != 0u), hi_1 = ((lane & 1u) != 0u);
const uint n_base = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
const uint k_slot = (lane & 1u) | (((lane >> 3u) & 1u) << 1u), sh_b = k_slot * 2u;
constexpr uint N_CHUNKS = uint(K / 384);
const ulong nt_ch_base = (ulong(expert) * uint(N >> 5) + nt) * N_CHUNKS;
const float inv = (gs[expert] / 2688.0f) * 128.0f;
bool tile_clean = false;
if constexpr (CLEAN_HINT) {
    constexpr uint HINT_W = (uint(N >> 5) + 31u) >> 5u;
    tile_clean = ((rnax::load_hint_u32(gs, uint(E) + expert * HINT_W + (nt >> 5u)) >> (nt & 31u)) & 1u) == 0u;
}
"""
        let issueAndChunks: String
        if isMx {
            let chunkInit = hot
                ? "            ulong ch_off = nt_ch_base * 584ul;\n"
                : """
            ulong ch_off = nt_ch_base * 584ul;
            uint sc_cur = reinterpret_cast<const device uint*>(chunk_buf + ch_off)[lane];
            uint4 w0_cur = chunk_buf[ch_off + 8ul + ulong(lane) * 2ul + 0ul];
            uint4 w1_cur = chunk_buf[ch_off + 8ul + ulong(lane) * 2ul + 1ul];
"""
            let chunkHead = hot
                ? "                uint sc_cur = reinterpret_cast<const device uint*>(chunk_buf + ch_off)[lane];\n"
                : ""
            let rBody = hot
                ? """
                    const ulong wb = ch_off + 8ul + ulong(r) * 64ul + ulong(lane) * 2ul;
                    const uint4 w0 = chunk_buf[wb + 0ul];
                    const uint4 w1 = chunk_buf[wb + 1ul];
                    issue(kt * 32u, w0.x, w0.z, w1.x, w1.z, bsc0, bsc1, bsc2, bsc3);
                    issue(kt * 32u + 16u, w0.y, w0.w, w1.y, w1.w, bsc0, bsc1, bsc2, bsc3);
"""
                : """
                    issue(kt * 32u, w0_cur.x, w0_cur.z, w1_cur.x, w1_cur.z, bsc0, bsc1, bsc2, bsc3);
                    const uint4 wh = uint4(w0_cur.y, w0_cur.w, w1_cur.y, w1_cur.w);
                    if (r + 1u < 9u) {
                        const ulong wbn = ch_off + 8ul + ulong(r + 1u) * 64ul;
                        w0_cur = chunk_buf[wbn + ulong(lane) * 2ul + 0ul];
                        w1_cur = chunk_buf[wbn + ulong(lane) * 2ul + 1ul];
                    } else if (ch + 1u < N_CHUNKS) {
                        const ulong nco = ch_off + 584ul;
                        sc_cur = reinterpret_cast<const device uint*>(chunk_buf + nco)[lane];
                        w0_cur = chunk_buf[nco + 8ul + ulong(lane) * 2ul + 0ul];
                        w1_cur = chunk_buf[nco + 8ul + ulong(lane) * 2ul + 1ul];
                    }
                    issue(kt * 32u + 16u, wh.x, wh.y, wh.z, wh.w, bsc0, bsc1, bsc2, bsc3);
"""
            issueAndChunks = """
        auto issue = [&](uint k_col, uint u0, uint u1, uint u2, uint u3,
                         bfloat bsc0, bfloat bsc1, bfloat bsc2, bfloat bsc3) __attribute__((always_inline)) {
            const vec<bfloat, 4> d0 = rnax::hw_e4m3x4_bf(as_type<uchar4>(u0)) * bsc0;
            const vec<bfloat, 4> d1 = rnax::hw_e4m3x4_bf(as_type<uchar4>(u1)) * bsc1;
            const vec<bfloat, 4> d2 = rnax::hw_e4m3x4_bf(as_type<uchar4>(u2)) * bsc2;
            const vec<bfloat, 4> d3 = rnax::hw_e4m3x4_bf(as_type<uchar4>(u3)) * bsc3;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                w[j] = d0[j]; w[4 + j] = d1[j]; w[8 + j] = d2[j]; w[12 + j] = d3[j];
            }
\(issueRows)        };
        auto run_chunks = [&](auto clean_tag) __attribute__((always_inline)) {
            constexpr bool CLEAN = decltype(clean_tag)::value;
\(chunkInit)            for (uint ch = 0u; ch < N_CHUNKS; ++ch) {
\(chunkHead)                const uint bcode = sc_cur >> 27u, sbase = 96u + bcode;
                #pragma clang loop unroll(disable)
                for (uint r = 0u; r < 9u; ++r) {
                    const uint kt = ch * 9u + r;
                    uint e_u8 = sbase + (sc_cur & 7u);
                    sc_cur >>= 3u;
                    if constexpr (!CLEAN) {
                        if (__builtin_expect(bcode >= 31u, 0)) {
                            const uint n_base = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
                            const uint k_slot = (lane & 1u) | (((lane >> 3u) & 1u) << 1u);
                            const uint row_idx = UP
                                ? (((nt * 16u + n_base + ((k_slot & 1u) << 3)) << 1) | (k_slot >> 1))
                                : (nt * 32u + n_base + (k_slot << 3));
                            e_u8 = uint(raw_s[(ulong(expert) * ulong(N) + row_idx) * ulong(K >> 5) + kt]);
                        }
                    }
                    const ushort sm = ushort(e_u8 << 7u), sx8 = simd_shuffle_xor(sm, 8u);
                    const ushort s01a = hi_y ? sx8 : sm, s23a = hi_y ? sm : sx8;
                    const ushort s01b = simd_shuffle_xor(s01a, 1u), s23b = simd_shuffle_xor(s23a, 1u);
                    const bfloat bsc0 = as_type<bfloat>(hi_1 ? s01b : s01a), bsc1 = as_type<bfloat>(hi_1 ? s01a : s01b);
                    const bfloat bsc2 = as_type<bfloat>(hi_1 ? s23b : s23a), bsc3 = as_type<bfloat>(hi_1 ? s23a : s23b);
\(rBody)                }
                ch_off += 584ul;
            }
        };
"""
        } else {
            let chunkInit = hot
                ? "            ulong ch_off = nt_ch_base * 416ul;\n"
                : """
            ulong ch_off = nt_ch_base * 416ul;
            uint4 sc_cur = chunk_buf[ch_off + lane];
            uint4 w_cur = chunk_buf[ch_off + 32ul + ulong(lane) * 2ul];
"""
            let chunkHead = hot
                ? "                uint4 sc_cur = chunk_buf[ch_off + lane];\n"
                : ""
            let hBody = hot
                ? """
                    #pragma clang loop unroll(disable)
                    for (uint h = 0u; h < 2u; ++h) {
                        const uint2 sa = (h == 0u) ? s01a : s23a;
                        const uint2 sb = simd_shuffle_xor(sa, 1u);
                        const uint4 w4 = chunk_buf[wb + ulong(h)];
                        const uint kh = kt * 4u + h * 2u;
                        issue(kh + 0u, hi_1 ? sb : sa, w4.xy);
                        issue(kh + 1u, hi_1 ? sa : sb, w4.zw);
                    }
"""
                : """
                    #pragma clang loop unroll(disable)
                    for (uint h = 0u; h < 2u; ++h) {
                        const uint4 w4 = w_cur;
                        if (h == 0u) {
                            w_cur = chunk_buf[wb + 1ul];
                        } else if (r + 1u < 6u) {
                            w_cur = chunk_buf[wb + 64ul];
                        } else if (ch + 1u < N_CHUNKS) {
                            const ulong nco = ch_off + 416ul;
                            sc_cur = chunk_buf[nco + lane];
                            w_cur = chunk_buf[nco + 32ul + ulong(lane) * 2ul];
                        }
                        const uint2 sa = (h == 0u) ? s01a : s23a;
                        const uint2 sb = simd_shuffle_xor(sa, 1u);
                        const uint kh = kt * 4u + h * 2u;
                        issue(kh + 0u, hi_1 ? sb : sa, w4.xy);
                        issue(kh + 1u, hi_1 ? sa : sb, w4.zw);
                    }
"""
            issueAndChunks = """
        auto issue = [&](uint k, uint2 sc_raw, uint2 ww) __attribute__((always_inline)) {
            const uint k_col = k * 16u;
            rnax::dec_w_bitf8_narrow<true, true, true>(as_type<half4>(sc_raw), ww.x, ww.y, 0u, w);
\(issueRows)        };
        auto run_chunks = [&](auto clean_tag) __attribute__((always_inline)) {
            constexpr bool CLEAN = decltype(clean_tag)::value;
\(chunkInit)            for (uint ch = 0u; ch < N_CHUNKS; ++ch) {
\(chunkHead)                const uchar4 bits = uchar4(sc_cur >> 30u);
                const uint bp = as_type<uint>(bits) << sh_b;
                uint bases = bp | simd_shuffle_xor(bp, 1u);
                bases |= simd_shuffle_xor(bases, 8u);
                const uchar4 b_u4 = as_type<uchar4>(bases);
                bool any_raw = false;
                if constexpr (!CLEAN) {
                    any_raw = (b_u4.x == 255u || b_u4.y == 255u || b_u4.z == 255u || b_u4.w == 255u);
                }
                #pragma clang loop unroll(disable)
                for (uint r = 0u; r < 6u; ++r) {
                    const uint kt = ch * 6u + r;
                    uchar4 s_u4 = b_u4 + uchar4(sc_cur & 31u);
                    sc_cur >>= 5u;
                    if constexpr (!CLEAN) {
                        if (__builtin_expect(any_raw, 0)) {
                            const ulong er0 = ulong(expert) * ulong(N), bpr = ulong(K >> 4), col = ulong(kt * 4u + k_slot);
                            if constexpr (UP) {
                                const uint g0 = nt * 16u + n_base;
                                if (b_u4.x == 255u) s_u4.x = raw_s[(er0 + g0 * 2u) * bpr + col];
                                if (b_u4.y == 255u) s_u4.y = raw_s[(er0 + (g0 + 8u) * 2u) * bpr + col];
                                if (b_u4.z == 255u) s_u4.z = raw_s[(er0 + g0 * 2u + 1u) * bpr + col];
                                if (b_u4.w == 255u) s_u4.w = raw_s[(er0 + (g0 + 8u) * 2u + 1u) * bpr + col];
                            } else {
                                const uint r0 = nt * 32u + n_base;
                                if (b_u4.x == 255u) s_u4.x = raw_s[(er0 + r0) * bpr + col];
                                if (b_u4.y == 255u) s_u4.y = raw_s[(er0 + r0 + 8u) * bpr + col];
                                if (b_u4.z == 255u) s_u4.z = raw_s[(er0 + r0 + 16u) * bpr + col];
                                if (b_u4.w == 255u) s_u4.w = raw_s[(er0 + r0 + 24u) * bpr + col];
                            }
                        }
                    }
                    const uint2 sc_self = as_type<uint2>(rnax::hw_e4m3x4_h128(s_u4));
                    const uint2 sc_x8 = simd_shuffle_xor(sc_self, 8u);
                    const uint2 s01a = hi_y ? sc_x8 : sc_self, s23a = hi_y ? sc_self : sc_x8;
                    const ulong wb = ch_off + 32ul + ulong(r) * 64ul + ulong(lane) * 2ul;
\(hBody)                }
                ch_off += 416ul;
            }
        };
"""
        }
        let cleanDispatch = wideStripCleanDispatch(isMx: isMx)
        return wideStripKernelWrap(
            hot: hot, isMx: isMx,
            source: #"""
\#(gridPreamble)\#(meta)const device uint4* chunk_buf = reinterpret_cast<const device uint4*>(chunks);
{
    constexpr auto desc = rnax::matmul2d_descriptor(
        16, 32, 16, false, true, true, rnax::matmul2d_descriptor::mode::multiply_accumulate);
    rnax::matmul2d<desc, metal::execution_simdgroup> op;
    auto a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto w = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using A = rnax::strip_as_t<decltype(a)>;
    using W = rnax::strip_as_t<decltype(w)>;
\#(accDecls)    const auto lo = a.get_multidimensional_index(ushort(0));
    const auto hi = a.get_multidimensional_index(ushort(4));
    const device bfloat* ax = UP ? x : x + size_t(start + uint(lo[1])) * uint(K) + uint(lo[0]);
    const int offset = (int(hi[1]) - int(lo[1])) * K + int(hi[0]) - int(lo[0]);
    auto read_pair = [&](uint col) __attribute__((always_inline)) {
        rnax::load_a4<0u>(a, ax + col, 0u);
        rnax::load_a4<4u>(a, ax + col + offset, 0u);
    };
    auto run_shape = [&](auto rows_tag, thread auto& c5_ref) __attribute__((always_inline)) {
        constexpr int R = decltype(rows_tag)::value;
\#(initAcc)\#(pDecls)\#(issueAndChunks)\#(cleanDispatch)    };
\#(dispatchAndStore)}
"""#)
    }

    private static func makeWideStripKernel(hot: Bool, isMx: Bool) -> MLXFast.MLXFastKernel {
        pfWideDbuf ? makeWideStripDbufKernel(hot: hot, isMx: isMx) : makeWideStripLegacyKernel(hot: hot, isMx: isMx)
    }

    /// Embedded-`sc5` + `gsWithHint` split-occupancy `wideStripV2` (`narrow` `R=1..3`, `hot` `R=4` dbuf / `R=4..6` legacy).
    private static let wideStripNarrowKernel = makeWideStripKernel(hot: false, isMx: false)
    private static let wideStripHotKernel = makeWideStripKernel(hot: true, isMx: false)

    /// Embedded-UE3 + `mxHint` split-occupancy `wideStripMX` (`narrow` `R=1..3`, `hot` `R=4` dbuf / `R=4..6` legacy).
    private static let wideStripMXNarrowKernel = makeWideStripKernel(hot: false, isMx: true)
    private static let wideStripMXHotKernel = makeWideStripKernel(hot: true, isMx: true)

    // Runtime Register-to-NAX cap64 1-dispatch NVFP4-sc5 kernel (ADAPT 1x4/2x2, BK=64 or zero-tgX GATHER_BK=32/16, zero-IPF)
    private static let regNaxNVFP4Kernel = MLXFast.metalKernel(
        name: "inkling2_regnax_nvfp4",
        inputNames: ["x", "tiles", "order", "chunks", "raw_s", "gs", "caps", "sc_lut"],
        outputNames: ["out"],
        source: #"""
int item0 = int(GRIDXY ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x);
uint xblk = GRIDXY ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
if constexpr (BAND_16) {
    const uint start = threadgroup_position_in_grid.y & ~15u;
    const uint width = min(16u, threadgroups_per_grid.y - start);
    const uint index = (threadgroup_position_in_grid.y - start) * threadgroups_per_grid.x + threadgroup_position_in_grid.x;
    item0 = int(start + index % width);
    xblk = index / width;
} else if constexpr (COL_BAND > 1 && !GRIDXY) {
    const uint b0 = (threadgroup_position_in_grid.y / uint(COL_BAND)) * uint(COL_BAND);
    const uint width = min(uint(COL_BAND), threadgroups_per_grid.y - b0);
    const uint index = (threadgroup_position_in_grid.y - b0) * threadgroups_per_grid.x + threadgroup_position_in_grid.x;
    xblk = b0 + index % width;
    item0 = int(index / width);
}
if constexpr (COMPACT_GRID) {
    if (tiles[item0 * 4] < 0) return;
} else {
    const int4 tmeta0 = *reinterpret_cast<const device int4*>(tiles + item0 * 4);
    if (tmeta0.x < 0) return;
    if constexpr (FAST_DEQ || INLINE_RAW || RANK_CB || GATHER_BK > 0) { if (uint(tmeta0.z) == 0u) return; }
}

constexpr uint NT = uint(2 * SGN * 32);
threadgroup vec<bfloat, 2> tg_lut[REGISTER_UNPACK ? 1 : 256];
if constexpr (!REGISTER_UNPACK) {
for (uint i = thread_index_in_threadgroup; i < 256u; i += NT)
    tg_lut[i] = vec<bfloat, 2>(rnax::E2M1_BF[i & 15u], rnax::E2M1_BF[i >> 4u]);
}
threadgroup bfloat tg_sc[RANK_CB ? 64 : 1];
if constexpr (RANK_CB) {
    if (thread_index_in_threadgroup < 64u) tg_sc[thread_index_in_threadgroup] = sc_lut[thread_index_in_threadgroup];
}
if constexpr (!REGISTER_UNPACK || RANK_CB) threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(disable)
for (int item = item0; ; ) {
const int4 tmeta = *reinterpret_cast<const device int4*>(tiles + item * 4);
const int expert = tmeta.x;
if (expert < 0) break;
const uint start = uint(tmeta.y), cnt = uint(tmeta.z), flag = uint(tmeta.w);

uint nt = 0u, m_off = 0u, m_rem = 0u;
if (cnt > 0u && rnax::assign_tile<LMODE, SGN, N, INTERLEAVE_FLAG>(cnt, flag, simdgroup_index_in_threadgroup, xblk, nt, m_off, m_rem)) {
const uint lane = thread_index_in_simdgroup;
const device uint4* chunk_buf = reinterpret_cast<const device uint4*>(chunks);
const bool hi_y = (((lane >> 3u) & 1u) != 0u), hi_1 = ((lane & 1u) != 0u);
const uint n_base = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
const uint k_slot = (lane & 1u) | (((lane >> 3u) & 1u) << 1u), sh_b = k_slot * 2u;
constexpr uint N_CHUNKS = uint(K / 384);
// Retain scalar casts for raw-cap and bands16 up, and all fit-only down warmups.
constexpr bool PAIR_CAST = UP ? (TABLE && !BAND_16) : !ALL_FIT;
const ulong nt_ch_base = (ulong(expert) * uint(N >> 5) + nt) * N_CHUNKS;
const float inv = (gs[expert] / 2688.0f) * ((REGISTER_UNPACK && NARROW_MUL) ? 128.0f : 1.0f);
bool tile_clean = ALL_FIT;
if constexpr (!ALL_FIT && CLEAN_HINT) {
    constexpr uint HINT_W = (uint(N >> 5) + 31u) >> 5u;
    tile_clean = ((rnax::load_hint_u32(gs, uint(E) + uint(expert) * HINT_W + (nt >> 5u)) >> (nt & 31u)) & 1u) == 0u;
}

auto run_shape = [&](auto tag_m0) __attribute__((always_inline)) {
    constexpr int M0 = decltype(tag_m0)::value;
    const uint r_lo = start + m_off, r_hi = r_lo + m_rem;
    if constexpr (GATHER_BK > 0) {
        constexpr bool DUAL16 = (TIGHT == 2 && GATHER_BK == 16 && USE_ACT);
        constexpr int OP_M = DUAL16 ? 16 : M0;
        constexpr auto desc0 = rnax::matmul2d_descriptor(
            OP_M, 32, GATHER_BK, false, true, true, rnax::matmul2d_descriptor::mode::multiply_accumulate);
        rnax::matmul2d<desc0, metal::execution_simdgroup> op0;
        auto wCT = op0.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();

        if constexpr (USE_ACT) {
            auto aCT = op0.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            auto cT0 = op0.template get_destination_cooperative_tensor<
                rnax::strip_as_t<decltype(aCT)>, rnax::strip_as_t<decltype(wCT)>, float>();
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < cT0.get_capacity(); ++i) if (cT0.is_valid_element(i)) cT0[i] = 0.0f;

            const uint ao0 = rnax::a_group_off<0u, UP>(aCT, order, r_lo, r_hi, uint(K), uint(TOPK));
            const uint ao1 = rnax::a_group_off<4u, UP>(aCT, order, r_lo, r_hi, uint(K), uint(TOPK));
            uint ao2 = 0u, ao3 = 0u, ao4 = 0u, ao5 = 0u, ao6 = 0u, ao7 = 0u;
            if constexpr (GATHER_BK == 32) {
                ao2 = rnax::a_group_off<8u, UP>(aCT, order, r_lo, r_hi, uint(K), uint(TOPK));
                ao3 = rnax::a_group_off<12u, UP>(aCT, order, r_lo, r_hi, uint(K), uint(TOPK));
                if constexpr (M0 == 32) {
                    ao4 = rnax::a_group_off<16u, UP>(aCT, order, r_lo, r_hi, uint(K), uint(TOPK));
                    ao5 = rnax::a_group_off<20u, UP>(aCT, order, r_lo, r_hi, uint(K), uint(TOPK));
                    ao6 = rnax::a_group_off<24u, UP>(aCT, order, r_lo, r_hi, uint(K), uint(TOPK));
                    ao7 = rnax::a_group_off<28u, UP>(aCT, order, r_lo, r_hi, uint(K), uint(TOPK));
                }
            } else if constexpr (DUAL16) {
                if constexpr (M0 == 32) {
                    ao2 = rnax::a_group_off<0u, UP>(aCT, order, r_lo + 16u, r_hi, uint(K), uint(TOPK));
                    ao3 = rnax::a_group_off<4u, UP>(aCT, order, r_lo + 16u, r_hi, uint(K), uint(TOPK));
                }
            } else {
                if constexpr (M0 == 32) {
                    ao2 = rnax::a_group_off<8u, UP>(aCT, order, r_lo, r_hi, uint(K), uint(TOPK));
                    ao3 = rnax::a_group_off<12u, UP>(aCT, order, r_lo, r_hi, uint(K), uint(TOPK));
                }
            }

            auto run_nv_act = [&](thread auto& cT1_ref) __attribute__((always_inline)) {
            auto run_nv_kloop = [&](auto clean_tag) __attribute__((always_inline)) {
            constexpr bool TILE_CLEAN = decltype(clean_tag)::value;
            ulong ch_off = nt_ch_base * 416ul;
            uint4 sc_cur = chunk_buf[ch_off + lane];
            uint4 w0_cur = chunk_buf[ch_off + 32ul + lane * 2u + 0u];
            uint4 w1_cur = chunk_buf[ch_off + 32ul + lane * 2u + 1u];

            for (uint ch = 0u; ch < N_CHUNKS; ++ch) {
                uchar4 b_u4 = uchar4(0u);
                bool any_raw = false;
                if constexpr (!DIRECT_RANK) {
                    const uchar4 bits = uchar4(sc_cur >> 30u);
                    const uint bp = as_type<uint>(bits) << sh_b;
                    uint bases = bp | simd_shuffle_xor(bp, 1u);
                    bases |= simd_shuffle_xor(bases, 8u);
                    b_u4 = as_type<uchar4>(bases);
                    if constexpr (!TILE_CLEAN) {
                        any_raw = (b_u4.x == 255u || b_u4.y == 255u || b_u4.z == 255u || b_u4.w == 255u);
                    }
                }
                #pragma clang loop unroll(disable)
                for (uint r = 0u; r < 6u; ++r) {
                    const uint kt = ch * 6u + r;
                    uchar4 s_u4 = b_u4 + uchar4(sc_cur & 31u);
                    sc_cur >>= 5u;
                    uint4 w0 = uint4(0u), w1 = uint4(0u);
                    if constexpr (TIGHT == 0) {
                        w0 = w0_cur; w1 = w1_cur;
                        if (r + 1u < 6u) {
                            const ulong wbn = ch_off + 32ul + ulong(r + 1u) * 64ul;
                            w0_cur = chunk_buf[wbn + lane * 2u + 0u];
                            w1_cur = chunk_buf[wbn + lane * 2u + 1u];
                        } else if (ch + 1u < N_CHUNKS) {
                            const ulong nco = ch_off + 416ul;
                            sc_cur = chunk_buf[nco + lane];
                            w0_cur = chunk_buf[nco + 32ul + lane * 2u + 0u];
                            w1_cur = chunk_buf[nco + 32ul + lane * 2u + 1u];
                        }
                    }
                    uint2 sc_self;
                    if constexpr (RANK_CB) {
                        if constexpr (!TILE_CLEAN) {
                            if (__builtin_expect(any_raw, 0)) {
                                const ulong er0 = ulong(expert) * ulong(N), bpr = ulong(K >> 4), col = ulong(kt * 4u + k_slot);
                                vec<bfloat, 4> sf;
                                if constexpr (UP) {
                                    const uint g0 = nt * 16u + n_base;
                                    sf[0] = (b_u4.x == 255u) ? rnax::hw_e4m3x4_bf(uchar4(raw_s[(er0 + g0 * 2u) * bpr + col], 0, 0, 0))[0] : tg_sc[s_u4.x];
                                    sf[1] = (b_u4.y == 255u) ? rnax::hw_e4m3x4_bf(uchar4(raw_s[(er0 + (g0 + 8u) * 2u) * bpr + col], 0, 0, 0))[0] : tg_sc[s_u4.y];
                                    sf[2] = (b_u4.z == 255u) ? rnax::hw_e4m3x4_bf(uchar4(raw_s[(er0 + g0 * 2u + 1u) * bpr + col], 0, 0, 0))[0] : tg_sc[s_u4.z];
                                    sf[3] = (b_u4.w == 255u) ? rnax::hw_e4m3x4_bf(uchar4(raw_s[(er0 + (g0 + 8u) * 2u + 1u) * bpr + col], 0, 0, 0))[0] : tg_sc[s_u4.w];
                                } else {
                                    const uint r0 = nt * 32u + n_base;
                                    sf[0] = (b_u4.x == 255u) ? rnax::hw_e4m3x4_bf(uchar4(raw_s[(er0 + r0) * bpr + col], 0, 0, 0))[0] : tg_sc[s_u4.x];
                                    sf[1] = (b_u4.y == 255u) ? rnax::hw_e4m3x4_bf(uchar4(raw_s[(er0 + r0 + 8u) * bpr + col], 0, 0, 0))[0] : tg_sc[s_u4.y];
                                    sf[2] = (b_u4.z == 255u) ? rnax::hw_e4m3x4_bf(uchar4(raw_s[(er0 + r0 + 16u) * bpr + col], 0, 0, 0))[0] : tg_sc[s_u4.z];
                                    sf[3] = (b_u4.w == 255u) ? rnax::hw_e4m3x4_bf(uchar4(raw_s[(er0 + r0 + 24u) * bpr + col], 0, 0, 0))[0] : tg_sc[s_u4.w];
                                }
                                sc_self = as_type<uint2>(sf);
                            } else {
                                sc_self = as_type<uint2>(vec<bfloat, 4>(tg_sc[s_u4.x], tg_sc[s_u4.y], tg_sc[s_u4.z], tg_sc[s_u4.w]));
                            }
                        } else {
                            sc_self = as_type<uint2>(vec<bfloat, 4>(tg_sc[s_u4.x], tg_sc[s_u4.y], tg_sc[s_u4.z], tg_sc[s_u4.w]));
                        }
                        if constexpr (REGISTER_UNPACK && NARROW_MUL) {
                            sc_self = as_type<uint2>(half4(as_type<vec<bfloat, 4>>(sc_self)) * 128.0h);
                        }
                    } else {
                        if constexpr (!TILE_CLEAN) {
                            if (__builtin_expect(any_raw, 0)) {
                                const ulong er0 = ulong(expert) * ulong(N), bpr = ulong(K >> 4), col = ulong(kt * 4u + k_slot);
                                if constexpr (UP) {
                                    const uint g0 = nt * 16u + n_base;
                                    if (b_u4.x == 255u) s_u4.x = raw_s[(er0 + g0 * 2u) * bpr + col];
                                    if (b_u4.y == 255u) s_u4.y = raw_s[(er0 + (g0 + 8u) * 2u) * bpr + col];
                                    if (b_u4.z == 255u) s_u4.z = raw_s[(er0 + g0 * 2u + 1u) * bpr + col];
                                    if (b_u4.w == 255u) s_u4.w = raw_s[(er0 + (g0 + 8u) * 2u + 1u) * bpr + col];
                                } else {
                                    const uint r0 = nt * 32u + n_base;
                                    if (b_u4.x == 255u) s_u4.x = raw_s[(er0 + r0) * bpr + col];
                                    if (b_u4.y == 255u) s_u4.y = raw_s[(er0 + r0 + 8u) * bpr + col];
                                    if (b_u4.z == 255u) s_u4.z = raw_s[(er0 + r0 + 16u) * bpr + col];
                                    if (b_u4.w == 255u) s_u4.w = raw_s[(er0 + r0 + 24u) * bpr + col];
                                }
                            }
                        }
                        if constexpr (REGISTER_UNPACK && NARROW_MUL) {
                            sc_self = as_type<uint2>(rnax::hw_e4m3x4_h128(s_u4));
                        } else {
                            sc_self = as_type<uint2>(rnax::hw_e4m3x4_bf(s_u4));
                        }
                    }
                    const uint2 sc_x8 = simd_shuffle_xor(sc_self, 8u);
                    const uint2 s01a = hi_y ? sc_x8 : sc_self, s23a = hi_y ? sc_self : sc_x8;
                    const uint2 s01b = simd_shuffle_xor(s01a, 1u);
                    const uint4 w0_use = (TIGHT == 0) ? w0 : w0_cur;
                    if constexpr (GATHER_BK == 32) {
                        rnax::load_act_bk32<M0>(aCT, x + kt * 64u, ao0, ao1, ao2, ao3, ao4, ao5, ao6, ao7);
                        rnax::gather_weights<REGISTER_UNPACK, UNPACK_12OP, NARROW_MUL, UNPACK_BITREV, PAIR_CAST>(hi_1 ? s01b : s01a, w0_use.x, w0_use.y, 0u,  tg_lut, wCT);
                        rnax::gather_weights<REGISTER_UNPACK, UNPACK_12OP, NARROW_MUL, UNPACK_BITREV, PAIR_CAST>(hi_1 ? s01a : s01b, w0_use.z, w0_use.w, 16u, tg_lut, wCT);
                        op0.run(aCT, wCT, cT0);
                    } else if constexpr (DUAL16) {
                        rnax::load_act_bk16<16>(aCT, x + kt * 64u + 0u, ao0, ao1, 0u, 0u);
                        rnax::gather_weights<REGISTER_UNPACK, UNPACK_12OP, NARROW_MUL, UNPACK_BITREV, PAIR_CAST>(hi_1 ? s01b : s01a, w0_use.x, w0_use.y, 0u, tg_lut, wCT);
                        op0.run(aCT, wCT, cT0);
                        if constexpr (M0 == 32) {
                            rnax::load_act_bk16<16>(aCT, x + kt * 64u + 0u, ao2, ao3, 0u, 0u);
                            op0.run(aCT, wCT, cT1_ref);
                        }
                        rnax::load_act_bk16<16>(aCT, x + kt * 64u + 16u, ao0, ao1, 0u, 0u);
                        rnax::gather_weights<REGISTER_UNPACK, UNPACK_12OP, NARROW_MUL, UNPACK_BITREV, PAIR_CAST>(hi_1 ? s01a : s01b, w0_use.z, w0_use.w, 0u, tg_lut, wCT);
                        op0.run(aCT, wCT, cT0);
                        if constexpr (M0 == 32) {
                            rnax::load_act_bk16<16>(aCT, x + kt * 64u + 16u, ao2, ao3, 0u, 0u);
                            op0.run(aCT, wCT, cT1_ref);
                        }
                    } else {
                        rnax::load_act_bk16<M0>(aCT, x + kt * 64u + 0u,  ao0, ao1, ao2, ao3);
                        rnax::gather_weights<REGISTER_UNPACK, UNPACK_12OP, NARROW_MUL, UNPACK_BITREV, PAIR_CAST>(hi_1 ? s01b : s01a, w0_use.x, w0_use.y, 0u, tg_lut, wCT);
                        op0.run(aCT, wCT, cT0);
                        rnax::load_act_bk16<M0>(aCT, x + kt * 64u + 16u, ao0, ao1, ao2, ao3);
                        rnax::gather_weights<REGISTER_UNPACK, UNPACK_12OP, NARROW_MUL, UNPACK_BITREV, PAIR_CAST>(hi_1 ? s01a : s01b, w0_use.z, w0_use.w, 0u, tg_lut, wCT);
                        op0.run(aCT, wCT, cT0);
                    }
                    if constexpr (TIGHT >= 1) {
                        w1 = w1_cur;
                        if (r + 1u < 6u) {
                            const ulong wbn = ch_off + 32ul + ulong(r + 1u) * 64ul;
                            w0_cur = chunk_buf[wbn + lane * 2u + 0u];
                            w1_cur = chunk_buf[wbn + lane * 2u + 1u];
                        } else if (ch + 1u < N_CHUNKS) {
                            const ulong nco = ch_off + 416ul;
                            sc_cur = chunk_buf[nco + lane];
                            w0_cur = chunk_buf[nco + 32ul + lane * 2u + 0u];
                            w1_cur = chunk_buf[nco + 32ul + lane * 2u + 1u];
                        }
                    }
                    const uint2 s23b = simd_shuffle_xor(s23a, 1u);
                    if constexpr (GATHER_BK == 32) {
                        rnax::load_act_bk32<M0>(aCT, x + kt * 64u + 32u, ao0, ao1, ao2, ao3, ao4, ao5, ao6, ao7);
                        rnax::gather_weights<REGISTER_UNPACK, UNPACK_12OP, NARROW_MUL, UNPACK_BITREV, PAIR_CAST>(hi_1 ? s23b : s23a, w1.x, w1.y, 0u,  tg_lut, wCT);
                        rnax::gather_weights<REGISTER_UNPACK, UNPACK_12OP, NARROW_MUL, UNPACK_BITREV, PAIR_CAST>(hi_1 ? s23a : s23b, w1.z, w1.w, 16u, tg_lut, wCT);
                        op0.run(aCT, wCT, cT0);
                    } else if constexpr (DUAL16) {
                        rnax::load_act_bk16<16>(aCT, x + kt * 64u + 32u, ao0, ao1, 0u, 0u);
                        rnax::gather_weights<REGISTER_UNPACK, UNPACK_12OP, NARROW_MUL, UNPACK_BITREV, PAIR_CAST>(hi_1 ? s23b : s23a, w1.x, w1.y, 0u, tg_lut, wCT);
                        op0.run(aCT, wCT, cT0);
                        if constexpr (M0 == 32) {
                            rnax::load_act_bk16<16>(aCT, x + kt * 64u + 32u, ao2, ao3, 0u, 0u);
                            op0.run(aCT, wCT, cT1_ref);
                        }
                        rnax::load_act_bk16<16>(aCT, x + kt * 64u + 48u, ao0, ao1, 0u, 0u);
                        rnax::gather_weights<REGISTER_UNPACK, UNPACK_12OP, NARROW_MUL, UNPACK_BITREV, PAIR_CAST>(hi_1 ? s23a : s23b, w1.z, w1.w, 0u, tg_lut, wCT);
                        op0.run(aCT, wCT, cT0);
                        if constexpr (M0 == 32) {
                            rnax::load_act_bk16<16>(aCT, x + kt * 64u + 48u, ao2, ao3, 0u, 0u);
                            op0.run(aCT, wCT, cT1_ref);
                        }
                    } else {
                        rnax::load_act_bk16<M0>(aCT, x + kt * 64u + 32u, ao0, ao1, ao2, ao3);
                        rnax::gather_weights<REGISTER_UNPACK, UNPACK_12OP, NARROW_MUL, UNPACK_BITREV, PAIR_CAST>(hi_1 ? s23b : s23a, w1.x, w1.y, 0u, tg_lut, wCT);
                        op0.run(aCT, wCT, cT0);
                        rnax::load_act_bk16<M0>(aCT, x + kt * 64u + 48u, ao0, ao1, ao2, ao3);
                        rnax::gather_weights<REGISTER_UNPACK, UNPACK_12OP, NARROW_MUL, UNPACK_BITREV, PAIR_CAST>(hi_1 ? s23a : s23b, w1.z, w1.w, 0u, tg_lut, wCT);
                        op0.run(aCT, wCT, cT0);
                    }
                }
                ch_off += 416ul;
            }
            };
            if constexpr (ALL_FIT) {
                run_nv_kloop(metal::integral_constant<bool, true>{});
            } else if constexpr (CLEAN_HINT) {
                if (__builtin_expect(tile_clean, 1)) {
                    run_nv_kloop(metal::integral_constant<bool, true>{});
                } else {
                    run_nv_kloop(metal::integral_constant<bool, false>{});
                }
            } else {
                run_nv_kloop(metal::integral_constant<bool, false>{});
            }
            if constexpr (DUAL16) {
                rnax::store_ct<UP, TABLE, true, N>(cT0, r_lo, r_lo, r_hi, 1u, nt, inv, caps, out);
                if constexpr (M0 == 32) {
                    rnax::store_ct<UP, TABLE, true, N>(cT1_ref, r_lo + 16u, r_lo, r_hi, 1u, nt, inv, caps, out);
                }
            } else {
                rnax::store_ct<UP, TABLE, true, N>(cT0, r_lo, r_lo, r_hi, uint(M0 / 16), nt, inv, caps, out);
            }
            };
            if constexpr (DUAL16 && M0 == 32) {
                auto cT1 = op0.template get_destination_cooperative_tensor<
                    rnax::strip_as_t<decltype(aCT)>, rnax::strip_as_t<decltype(wCT)>, float>();
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < cT1.get_capacity(); ++i) if (cT1.is_valid_element(i)) cT1[i] = 0.0f;
                run_nv_act(cT1);
            } else {
                int dummy_ct1 = 0;
                run_nv_act(dummy_ct1);
            }
        } else {
            const uint total_rows = uint(x_shape[0]);
            const uint base_row = (r_lo + uint(M0) <= total_rows) ? r_lo : (total_rows - uint(M0));
            metal::tensor<device bfloat, metal::extents<int, metal::dynamic_extent, metal::dynamic_extent>, metal::tensor_inline> tX0(
                const_cast<device bfloat*>(x + size_t(base_row) * uint(K)),
                metal::extents<int, metal::dynamic_extent, metal::dynamic_extent>(K, M0));
            auto sX0 = tX0.template slice<GATHER_BK, M0>(0, 0);
            auto cT0 = op0.template get_destination_cooperative_tensor<
                rnax::strip_as_t<decltype(sX0)>, rnax::strip_as_t<decltype(wCT)>, float>();
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < cT0.get_capacity(); ++i) if (cT0.is_valid_element(i)) cT0[i] = 0.0f;

            ulong ch_off = nt_ch_base * 416ul;
            uint4 sc_cur = chunk_buf[ch_off + lane];
            uint4 w0_cur = chunk_buf[ch_off + 32ul + lane * 2u + 0u];
            uint4 w1_cur = chunk_buf[ch_off + 32ul + lane * 2u + 1u];

            for (uint ch = 0u; ch < N_CHUNKS; ++ch) {
                uchar4 b_u4 = uchar4(0u);
                bool any_raw = false;
                if constexpr (!DIRECT_RANK) {
                    const uchar4 bits = uchar4(sc_cur >> 30u);
                    const uint bp = as_type<uint>(bits) << sh_b;
                    uint bases = bp | simd_shuffle_xor(bp, 1u);
                    bases |= simd_shuffle_xor(bases, 8u);
                    b_u4 = as_type<uchar4>(bases);
                    any_raw = !ALL_FIT && (b_u4.x == 255u || b_u4.y == 255u || b_u4.z == 255u || b_u4.w == 255u);
                }
                #pragma clang loop unroll(disable)
                for (uint r = 0u; r < 6u; ++r) {
                    const uint kt = ch * 6u + r;
                    uchar4 s_u4 = b_u4 + uchar4(sc_cur & 31u);
                    sc_cur >>= 5u;
                    uint4 w0 = uint4(0u), w1 = uint4(0u);
                    if constexpr (TIGHT == 0) {
                        w0 = w0_cur; w1 = w1_cur;
                        if (r + 1u < 6u) {
                            const ulong wbn = ch_off + 32ul + ulong(r + 1u) * 64ul;
                            w0_cur = chunk_buf[wbn + lane * 2u + 0u];
                            w1_cur = chunk_buf[wbn + lane * 2u + 1u];
                        } else if (ch + 1u < N_CHUNKS) {
                            const ulong nco = ch_off + 416ul;
                            sc_cur = chunk_buf[nco + lane];
                            w0_cur = chunk_buf[nco + 32ul + lane * 2u + 0u];
                            w1_cur = chunk_buf[nco + 32ul + lane * 2u + 1u];
                        }
                    }
                    uint2 sc_self;
                    if constexpr (RANK_CB) {
                        if constexpr (!ALL_FIT) {
                            if (__builtin_expect(any_raw, 0)) {
                                const ulong er0 = ulong(expert) * ulong(N), bpr = ulong(K >> 4), col = ulong(kt * 4u + k_slot);
                                vec<bfloat, 4> sf;
                                const uint r0 = nt * 32u + n_base;
                                sf[0] = (b_u4.x == 255u) ? rnax::hw_e4m3x4_bf(uchar4(raw_s[(er0 + r0) * bpr + col], 0, 0, 0))[0] : tg_sc[s_u4.x];
                                sf[1] = (b_u4.y == 255u) ? rnax::hw_e4m3x4_bf(uchar4(raw_s[(er0 + r0 + 8u) * bpr + col], 0, 0, 0))[0] : tg_sc[s_u4.y];
                                sf[2] = (b_u4.z == 255u) ? rnax::hw_e4m3x4_bf(uchar4(raw_s[(er0 + r0 + 16u) * bpr + col], 0, 0, 0))[0] : tg_sc[s_u4.z];
                                sf[3] = (b_u4.w == 255u) ? rnax::hw_e4m3x4_bf(uchar4(raw_s[(er0 + r0 + 24u) * bpr + col], 0, 0, 0))[0] : tg_sc[s_u4.w];
                                sc_self = as_type<uint2>(sf);
                            } else {
                                sc_self = as_type<uint2>(vec<bfloat, 4>(tg_sc[s_u4.x], tg_sc[s_u4.y], tg_sc[s_u4.z], tg_sc[s_u4.w]));
                            }
                        } else {
                            sc_self = as_type<uint2>(vec<bfloat, 4>(tg_sc[s_u4.x], tg_sc[s_u4.y], tg_sc[s_u4.z], tg_sc[s_u4.w]));
                        }
                        if constexpr (REGISTER_UNPACK && NARROW_MUL) {
                            sc_self = as_type<uint2>(half4(as_type<vec<bfloat, 4>>(sc_self)) * 128.0h);
                        }
                    } else {
                        if constexpr (!ALL_FIT) {
                            if (__builtin_expect(any_raw, 0)) {
                                const ulong er0 = ulong(expert) * ulong(N), bpr = ulong(K >> 4), col = ulong(kt * 4u + k_slot);
                                const uint r0 = nt * 32u + n_base;
                                if (b_u4.x == 255u) s_u4.x = raw_s[(er0 + r0) * bpr + col];
                                if (b_u4.y == 255u) s_u4.y = raw_s[(er0 + r0 + 8u) * bpr + col];
                                if (b_u4.z == 255u) s_u4.z = raw_s[(er0 + r0 + 16u) * bpr + col];
                                if (b_u4.w == 255u) s_u4.w = raw_s[(er0 + r0 + 24u) * bpr + col];
                            }
                        }
                        if constexpr (REGISTER_UNPACK && NARROW_MUL) {
                            sc_self = as_type<uint2>(rnax::hw_e4m3x4_h128(s_u4));
                        } else {
                            sc_self = as_type<uint2>(rnax::hw_e4m3x4_bf(s_u4));
                        }
                    }
                    const uint2 sc_x8 = simd_shuffle_xor(sc_self, 8u);
                    const uint2 s01a = hi_y ? sc_x8 : sc_self, s23a = hi_y ? sc_self : sc_x8;
                    const uint2 s01b = simd_shuffle_xor(s01a, 1u);
                    const uint4 w0_use = (TIGHT == 0) ? w0 : w0_cur;
                    if constexpr (GATHER_BK == 32) {
                        rnax::gather_weights<REGISTER_UNPACK, UNPACK_12OP, NARROW_MUL, UNPACK_BITREV, PAIR_CAST>(hi_1 ? s01b : s01a, w0_use.x, w0_use.y, 0u,  tg_lut, wCT);
                        rnax::gather_weights<REGISTER_UNPACK, UNPACK_12OP, NARROW_MUL, UNPACK_BITREV, PAIR_CAST>(hi_1 ? s01a : s01b, w0_use.z, w0_use.w, 16u, tg_lut, wCT);
                        auto sa0 = tX0.template slice<32, M0>(int(kt * 64u), 0);
                        op0.run(sa0, wCT, cT0);
                    } else {
                        rnax::gather_weights<REGISTER_UNPACK, UNPACK_12OP, NARROW_MUL, UNPACK_BITREV, PAIR_CAST>(hi_1 ? s01b : s01a, w0_use.x, w0_use.y, 0u, tg_lut, wCT);
                        auto sa0 = tX0.template slice<16, M0>(int(kt * 64u + 0u), 0);
                        op0.run(sa0, wCT, cT0);
                        rnax::gather_weights<REGISTER_UNPACK, UNPACK_12OP, NARROW_MUL, UNPACK_BITREV, PAIR_CAST>(hi_1 ? s01a : s01b, w0_use.z, w0_use.w, 0u, tg_lut, wCT);
                        auto sa1 = tX0.template slice<16, M0>(int(kt * 64u + 16u), 0);
                        op0.run(sa1, wCT, cT0);
                    }
                    if constexpr (TIGHT >= 1) {
                        w1 = w1_cur;
                        if (r + 1u < 6u) {
                            const ulong wbn = ch_off + 32ul + ulong(r + 1u) * 64ul;
                            w0_cur = chunk_buf[wbn + lane * 2u + 0u];
                            w1_cur = chunk_buf[wbn + lane * 2u + 1u];
                        } else if (ch + 1u < N_CHUNKS) {
                            const ulong nco = ch_off + 416ul;
                            sc_cur = chunk_buf[nco + lane];
                            w0_cur = chunk_buf[nco + 32ul + lane * 2u + 0u];
                            w1_cur = chunk_buf[nco + 32ul + lane * 2u + 1u];
                        }
                    }
                    const uint2 s23b = simd_shuffle_xor(s23a, 1u);
                    if constexpr (GATHER_BK == 32) {
                        rnax::gather_weights<REGISTER_UNPACK, UNPACK_12OP, NARROW_MUL, UNPACK_BITREV, PAIR_CAST>(hi_1 ? s23b : s23a, w1.x, w1.y, 0u,  tg_lut, wCT);
                        rnax::gather_weights<REGISTER_UNPACK, UNPACK_12OP, NARROW_MUL, UNPACK_BITREV, PAIR_CAST>(hi_1 ? s23a : s23b, w1.z, w1.w, 16u, tg_lut, wCT);
                        auto sa2 = tX0.template slice<32, M0>(int(kt * 64u + 32u), 0);
                        op0.run(sa2, wCT, cT0);
                    } else {
                        rnax::gather_weights<REGISTER_UNPACK, UNPACK_12OP, NARROW_MUL, UNPACK_BITREV, PAIR_CAST>(hi_1 ? s23b : s23a, w1.x, w1.y, 0u, tg_lut, wCT);
                        auto sa2 = tX0.template slice<16, M0>(int(kt * 64u + 32u), 0);
                        op0.run(sa2, wCT, cT0);
                        rnax::gather_weights<REGISTER_UNPACK, UNPACK_12OP, NARROW_MUL, UNPACK_BITREV, PAIR_CAST>(hi_1 ? s23a : s23b, w1.z, w1.w, 0u, tg_lut, wCT);
                        auto sa3 = tX0.template slice<16, M0>(int(kt * 64u + 48u), 0);
                        op0.run(sa3, wCT, cT0);
                    }
                }
                ch_off += 416ul;
            }
            rnax::store_ct<UP, TABLE, true, N>(cT0, base_row, r_lo, r_hi, uint(M0 / 16), nt, inv, caps, out);
        }
    } else {
    const uint total_rows = uint(x_shape[0]);
    const uint base_row = (r_lo + uint(M0) <= total_rows) ? r_lo : (total_rows - uint(M0));
    metal::tensor<device bfloat, metal::extents<int, metal::dynamic_extent, metal::dynamic_extent>, metal::tensor_inline> tX0(
        const_cast<device bfloat*>(x + size_t(base_row) * uint(K)),
        metal::extents<int, metal::dynamic_extent, metal::dynamic_extent>(K, M0));
    constexpr auto desc0 = rnax::matmul2d_descriptor(
        M0, 32, 64, false, true, true, rnax::matmul2d_descriptor::mode::multiply_accumulate);
    rnax::matmul2d<desc0, metal::execution_simdgroup> op0;
    auto wCT = op0.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto sX0 = tX0.template slice<64, M0>(0, 0);
    auto cT0 = op0.template get_destination_cooperative_tensor<
        rnax::strip_as_t<decltype(sX0)>, rnax::strip_as_t<decltype(wCT)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT0.get_capacity(); ++i) if (cT0.is_valid_element(i)) cT0[i] = 0.0f;

    ulong ch_off = nt_ch_base * 416ul;
    uint4 sc_cur = chunk_buf[ch_off + lane];
    uint4 w0_cur = chunk_buf[ch_off + 32ul + lane * 2u + 0u];
    uint4 w1_cur = chunk_buf[ch_off + 32ul + lane * 2u + 1u];

    for (uint ch = 0u; ch < N_CHUNKS; ++ch) {
        if constexpr (RANK_CB || INLINE_RAW) {
            uchar4 b_u4 = uchar4(0u);
            bool any_raw = false;
            if constexpr (!DIRECT_RANK) {
                const uchar4 bits = uchar4(sc_cur >> 30u);
                const uint bp = as_type<uint>(bits) << sh_b;
                uint bases = bp | simd_shuffle_xor(bp, 1u);
                bases |= simd_shuffle_xor(bases, 8u);
                b_u4 = as_type<uchar4>(bases);
                any_raw = !ALL_FIT && (b_u4.x == 255u || b_u4.y == 255u || b_u4.z == 255u || b_u4.w == 255u);
            }
            #pragma clang loop unroll(disable)
            for (uint r = 0u; r < 6u; ++r) {
                const uint kt = ch * 6u + r;
                const uint4 w0 = w0_cur, w1 = w1_cur;
                uchar4 s_u4 = DIRECT_RANK ? uchar4(sc_cur & 31u) : (b_u4 + uchar4(sc_cur & 31u));
                sc_cur >>= 5u;
                if (r + 1u < 6u) {
                    const ulong wbn = ch_off + 32ul + ulong(r + 1u) * 64ul;
                    w0_cur = chunk_buf[wbn + lane * 2u + 0u];
                    w1_cur = chunk_buf[wbn + lane * 2u + 1u];
                } else if (ch + 1u < N_CHUNKS) {
                    const ulong nco = ch_off + 416ul;
                    sc_cur = chunk_buf[nco + lane];
                    w0_cur = chunk_buf[nco + 32ul + lane * 2u + 0u];
                    w1_cur = chunk_buf[nco + 32ul + lane * 2u + 1u];
                }
                uint2 sc_self;
                if constexpr (RANK_CB) {
                    if constexpr (!ALL_FIT) {
                        if (__builtin_expect(any_raw, 0)) {
                            const ulong er0 = ulong(expert) * ulong(N), bpr = ulong(K >> 4), col = ulong(kt * 4u + k_slot);
                            vec<bfloat, 4> sf;
                            if constexpr (UP) {
                                const uint g0 = nt * 16u + n_base;
                                sf[0] = (b_u4.x == 255u) ? rnax::hw_e4m3x4_bf(uchar4(raw_s[(er0 + g0 * 2u) * bpr + col], 0, 0, 0))[0] : tg_sc[s_u4.x];
                                sf[1] = (b_u4.y == 255u) ? rnax::hw_e4m3x4_bf(uchar4(raw_s[(er0 + (g0 + 8u) * 2u) * bpr + col], 0, 0, 0))[0] : tg_sc[s_u4.y];
                                sf[2] = (b_u4.z == 255u) ? rnax::hw_e4m3x4_bf(uchar4(raw_s[(er0 + g0 * 2u + 1u) * bpr + col], 0, 0, 0))[0] : tg_sc[s_u4.z];
                                sf[3] = (b_u4.w == 255u) ? rnax::hw_e4m3x4_bf(uchar4(raw_s[(er0 + (g0 + 8u) * 2u + 1u) * bpr + col], 0, 0, 0))[0] : tg_sc[s_u4.w];
                            } else {
                                const uint r0 = nt * 32u + n_base;
                                sf[0] = (b_u4.x == 255u) ? rnax::hw_e4m3x4_bf(uchar4(raw_s[(er0 + r0) * bpr + col], 0, 0, 0))[0] : tg_sc[s_u4.x];
                                sf[1] = (b_u4.y == 255u) ? rnax::hw_e4m3x4_bf(uchar4(raw_s[(er0 + r0 + 8u) * bpr + col], 0, 0, 0))[0] : tg_sc[s_u4.y];
                                sf[2] = (b_u4.z == 255u) ? rnax::hw_e4m3x4_bf(uchar4(raw_s[(er0 + r0 + 16u) * bpr + col], 0, 0, 0))[0] : tg_sc[s_u4.z];
                                sf[3] = (b_u4.w == 255u) ? rnax::hw_e4m3x4_bf(uchar4(raw_s[(er0 + r0 + 24u) * bpr + col], 0, 0, 0))[0] : tg_sc[s_u4.w];
                            }
                            sc_self = as_type<uint2>(sf);
                        } else {
                            sc_self = as_type<uint2>(vec<bfloat, 4>(tg_sc[s_u4.x], tg_sc[s_u4.y], tg_sc[s_u4.z], tg_sc[s_u4.w]));
                        }
                    } else {
                        sc_self = as_type<uint2>(vec<bfloat, 4>(tg_sc[s_u4.x], tg_sc[s_u4.y], tg_sc[s_u4.z], tg_sc[s_u4.w]));
                    }
                } else {
                    if constexpr (!ALL_FIT) {
                        if (__builtin_expect(any_raw, 0)) {
                            const ulong er0 = ulong(expert) * ulong(N), bpr = ulong(K >> 4), col = ulong(kt * 4u + k_slot);
                            if constexpr (UP) {
                                const uint g0 = nt * 16u + n_base;
                                if (b_u4.x == 255u) s_u4.x = raw_s[(er0 + g0 * 2u) * bpr + col];
                                if (b_u4.y == 255u) s_u4.y = raw_s[(er0 + (g0 + 8u) * 2u) * bpr + col];
                                if (b_u4.z == 255u) s_u4.z = raw_s[(er0 + g0 * 2u + 1u) * bpr + col];
                                if (b_u4.w == 255u) s_u4.w = raw_s[(er0 + (g0 + 8u) * 2u + 1u) * bpr + col];
                            } else {
                                const uint r0 = nt * 32u + n_base;
                                if (b_u4.x == 255u) s_u4.x = raw_s[(er0 + r0) * bpr + col];
                                if (b_u4.y == 255u) s_u4.y = raw_s[(er0 + r0 + 8u) * bpr + col];
                                if (b_u4.z == 255u) s_u4.z = raw_s[(er0 + r0 + 16u) * bpr + col];
                                if (b_u4.w == 255u) s_u4.w = raw_s[(er0 + r0 + 24u) * bpr + col];
                            }
                        }
                    }
                    sc_self = as_type<uint2>(rnax::hw_e4m3x4_bf(s_u4));
                }
                const uint2 sc_x8 = simd_shuffle_xor(sc_self, 8u);
                const uint2 s01a = hi_y ? sc_x8 : sc_self, s23a = hi_y ? sc_self : sc_x8;
                const uint2 s01b = simd_shuffle_xor(s01a, 1u), s23b = simd_shuffle_xor(s23a, 1u);
                rnax::dec_w_bf_sc(as_type<vec<bfloat, 4>>(hi_1 ? s01b : s01a), w0.x, w0.y, 0u,  tg_lut, wCT);
                rnax::dec_w_bf_sc(as_type<vec<bfloat, 4>>(hi_1 ? s01a : s01b), w0.z, w0.w, 16u, tg_lut, wCT);
                rnax::dec_w_bf_sc(as_type<vec<bfloat, 4>>(hi_1 ? s23b : s23a), w1.x, w1.y, 32u, tg_lut, wCT);
                rnax::dec_w_bf_sc(as_type<vec<bfloat, 4>>(hi_1 ? s23a : s23b), w1.z, w1.w, 48u, tg_lut, wCT);
                auto s0 = tX0.template slice<64, M0>(int(kt * 64u), 0);
                op0.run(s0, wCT, cT0);
            }
        } else {
            const uchar4 bits = uchar4(sc_cur >> 30u);
            const uint bp = as_type<uint>(bits) << sh_b;
            uint bases = bp | simd_shuffle_xor(bp, 1u);
            bases |= simd_shuffle_xor(bases, 8u);
            const uchar4 b_u4 = as_type<uchar4>(bases);
            const bool any_raw = !ALL_FIT && (b_u4.x == 255u || b_u4.y == 255u || b_u4.z == 255u || b_u4.w == 255u);

            if constexpr (FAST_DEQ) {
                auto run_chunk_r = [&](auto tag_raw) {
                    constexpr bool DO_RAW = decltype(tag_raw)::value;
                    #pragma clang loop unroll(disable)
                    for (uint r = 0u; r < 6u; ++r) {
                        const uint kt = ch * 6u + r;
                        const uint4 w0 = w0_cur, w1 = w1_cur;
                        uchar4 s_u4 = b_u4 + uchar4(sc_cur & 31u);
                        sc_cur >>= 5u;
                        if (r + 1u < 6u) {
                            const ulong wbn = ch_off + 32ul + ulong(r + 1u) * 64ul;
                            w0_cur = chunk_buf[wbn + lane * 2u + 0u];
                            w1_cur = chunk_buf[wbn + lane * 2u + 1u];
                        } else if (ch + 1u < N_CHUNKS) {
                            const ulong nco = ch_off + 416ul;
                            sc_cur = chunk_buf[nco + lane];
                            w0_cur = chunk_buf[nco + 32ul + lane * 2u + 0u];
                            w1_cur = chunk_buf[nco + 32ul + lane * 2u + 1u];
                        }
                        if constexpr (DO_RAW) {
                            if (any_raw) {
                                const ulong er0 = ulong(expert) * ulong(N), bpr = ulong(K >> 4), col = ulong(kt * 4u + k_slot);
                                if constexpr (UP) {
                                    const uint g0 = nt * 16u + n_base;
                                    if (b_u4.x == 255u) s_u4.x = raw_s[(er0 + g0 * 2u) * bpr + col];
                                    if (b_u4.y == 255u) s_u4.y = raw_s[(er0 + (g0 + 8u) * 2u) * bpr + col];
                                    if (b_u4.z == 255u) s_u4.z = raw_s[(er0 + g0 * 2u + 1u) * bpr + col];
                                    if (b_u4.w == 255u) s_u4.w = raw_s[(er0 + (g0 + 8u) * 2u + 1u) * bpr + col];
                                } else {
                                    const uint r0 = nt * 32u + n_base;
                                    if (b_u4.x == 255u) s_u4.x = raw_s[(er0 + r0) * bpr + col];
                                    if (b_u4.y == 255u) s_u4.y = raw_s[(er0 + r0 + 8u) * bpr + col];
                                    if (b_u4.z == 255u) s_u4.z = raw_s[(er0 + r0 + 16u) * bpr + col];
                                    if (b_u4.w == 255u) s_u4.w = raw_s[(er0 + r0 + 24u) * bpr + col];
                                }
                            }
                        }
                        const uint2 sc_self = as_type<uint2>(rnax::hw_e4m3x4_bf(s_u4));
                        const uint2 sc_x8 = simd_shuffle_xor(sc_self, 8u);
                        const uint2 s01a = hi_y ? sc_x8 : sc_self, s23a = hi_y ? sc_self : sc_x8;
                        const uint2 s01b = simd_shuffle_xor(s01a, 1u), s23b = simd_shuffle_xor(s23a, 1u);
                        rnax::dec_w_bf_sc(as_type<vec<bfloat, 4>>(hi_1 ? s01b : s01a), w0.x, w0.y, 0u,  tg_lut, wCT);
                        rnax::dec_w_bf_sc(as_type<vec<bfloat, 4>>(hi_1 ? s01a : s01b), w0.z, w0.w, 16u, tg_lut, wCT);
                        rnax::dec_w_bf_sc(as_type<vec<bfloat, 4>>(hi_1 ? s23b : s23a), w1.x, w1.y, 32u, tg_lut, wCT);
                        rnax::dec_w_bf_sc(as_type<vec<bfloat, 4>>(hi_1 ? s23a : s23b), w1.z, w1.w, 48u, tg_lut, wCT);
                        auto s0 = tX0.template slice<64, M0>(int(kt * 64u), 0);
                        op0.run(s0, wCT, cT0);
                    }
                };
                if constexpr (ALL_FIT) {
                    run_chunk_r(metal::integral_constant<bool, false>{});
                } else if (__builtin_expect(!simd_any(any_raw), 1)) {
                    run_chunk_r(metal::integral_constant<bool, false>{});
                } else {
                    run_chunk_r(metal::integral_constant<bool, true>{});
                }
            } else {
                #pragma clang loop unroll(disable)
                for (uint r = 0u; r < 6u; ++r) {
                    const uint kt = ch * 6u + r;
                    const uint4 w0 = w0_cur, w1 = w1_cur;
                    uchar4 s_u4 = b_u4 + uchar4(sc_cur & 31u);
                    sc_cur >>= 5u;
                    if (r + 1u < 6u) {
                        const ulong wbn = ch_off + 32ul + ulong(r + 1u) * 64ul;
                        w0_cur = chunk_buf[wbn + lane * 2u + 0u];
                        w1_cur = chunk_buf[wbn + lane * 2u + 1u];
                    } else if (ch + 1u < N_CHUNKS) {
                        const ulong nco = ch_off + 416ul;
                        sc_cur = chunk_buf[nco + lane];
                        w0_cur = chunk_buf[nco + 32ul + lane * 2u + 0u];
                        w1_cur = chunk_buf[nco + 32ul + lane * 2u + 1u];
                    }
                    if constexpr (!ALL_FIT) {
                        if (__builtin_expect(any_raw, 0)) {
                            const ulong er0 = ulong(expert) * ulong(N), bpr = ulong(K >> 4), col = ulong(kt * 4u + k_slot);
                            if constexpr (UP) {
                                const uint g0 = nt * 16u + n_base;
                                if (b_u4.x == 255u) s_u4.x = raw_s[(er0 + g0 * 2u) * bpr + col];
                                if (b_u4.y == 255u) s_u4.y = raw_s[(er0 + (g0 + 8u) * 2u) * bpr + col];
                                if (b_u4.z == 255u) s_u4.z = raw_s[(er0 + g0 * 2u + 1u) * bpr + col];
                                if (b_u4.w == 255u) s_u4.w = raw_s[(er0 + (g0 + 8u) * 2u + 1u) * bpr + col];
                            } else {
                                const uint r0 = nt * 32u + n_base;
                                if (b_u4.x == 255u) s_u4.x = raw_s[(er0 + r0) * bpr + col];
                                if (b_u4.y == 255u) s_u4.y = raw_s[(er0 + r0 + 8u) * bpr + col];
                                if (b_u4.z == 255u) s_u4.z = raw_s[(er0 + r0 + 16u) * bpr + col];
                                if (b_u4.w == 255u) s_u4.w = raw_s[(er0 + r0 + 24u) * bpr + col];
                            }
                        }
                    }
                    const uint sm = as_type<uint>(s_u4), sx8 = simd_shuffle_xor(sm, 8u);
                    const uint s01a = hi_y ? sx8 : sm, s23a = hi_y ? sm : sx8;
                    const uint s01b = simd_shuffle_xor(s01a, 1u), s23b = simd_shuffle_xor(s23a, 1u);
                    rnax::dec_w_bf(hi_1 ? s01b : s01a, w0.x, w0.y, 0u,  tg_lut, wCT);
                    rnax::dec_w_bf(hi_1 ? s01a : s01b, w0.z, w0.w, 16u, tg_lut, wCT);
                    rnax::dec_w_bf(hi_1 ? s23b : s23a, w1.x, w1.y, 32u, tg_lut, wCT);
                    rnax::dec_w_bf(hi_1 ? s23a : s23b, w1.z, w1.w, 48u, tg_lut, wCT);
                    auto s0 = tX0.template slice<64, M0>(int(kt * 64u), 0);
                    op0.run(s0, wCT, cT0);
                }
            }
        }
        ch_off += 416ul;
    }
    rnax::store_ct<UP, TABLE, true, N>(cT0, base_row, r_lo, r_hi, uint(M0 / 16), nt, inv, caps, out);
    }
};
if (m_rem <= 16u) run_shape(metal::integral_constant<int, 16>{});
else              run_shape(metal::integral_constant<int, 32>{});
}
if constexpr (!COMPACT_GRID) {
    break;
} else {
    item += int(GRIDXY ? threadgroups_per_grid.y : threadgroups_per_grid.x);
    if (item >= (int(tiles_shape[0]) >> 2)) break;
}
}
"""#,
        header: activationHeader + "\n" + regNaxHeader)

    // Runtime Register-to-NAX cap64 1-dispatch MXFP8-UE3 + HW FP8 kernel (0 B TG, 0 barriers, zero-IPF)
    private static let regNaxMXFP8Kernel = MLXFast.metalKernel(
        name: "inkling2_regnax_mxfp8",
        inputNames: ["x", "tiles", "order", "chunks", "raw_s", "caps"],
        outputNames: ["out"],
        source: #"""
int item0 = int(GRIDXY ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x);
uint xblk = GRIDXY ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
if constexpr (COL_BAND > 1 && !GRIDXY) {
    const uint b0 = (threadgroup_position_in_grid.y / uint(COL_BAND)) * uint(COL_BAND);
    const uint width = min(uint(COL_BAND), threadgroups_per_grid.y - b0);
    const uint index = (threadgroup_position_in_grid.y - b0) * threadgroups_per_grid.x + threadgroup_position_in_grid.x;
    xblk = b0 + index % width;
    item0 = int(index / width);
}
if constexpr (COMPACT_GRID) {
    if (tiles[item0 * 4] < 0) return;
} else {
    const int4 tmeta0 = *reinterpret_cast<const device int4*>(tiles + item0 * 4);
    if (tmeta0.x < 0 || uint(tmeta0.z) == 0u) return;
}

#pragma clang loop unroll(disable)
for (int item = item0; ; ) {
const int4 tmeta = *reinterpret_cast<const device int4*>(tiles + item * 4);
const int expert = tmeta.x;
if (expert < 0) break;
const uint start = uint(tmeta.y), cnt = uint(tmeta.z), flag = uint(tmeta.w);
uint nt = 0u, m_off = 0u, m_rem = 0u;
if (cnt > 0u && rnax::assign_tile<LMODE, SGN, N, INTERLEAVE_FLAG>(cnt, flag, simdgroup_index_in_threadgroup, xblk, nt, m_off, m_rem)) {
const uint lane = thread_index_in_simdgroup;
const device uint4* chunk_buf = reinterpret_cast<const device uint4*>(chunks);
const bool hi_y = (((lane >> 3u) & 1u) != 0u), hi_1 = ((lane & 1u) != 0u);
const uint n_base = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
const uint k_slot = (lane & 1u) | (((lane >> 3u) & 1u) << 1u);
constexpr uint N_CHUNKS = uint(K / 288);
const ulong nt_ch_base = (ulong(expert) * uint(N >> 5) + nt) * N_CHUNKS;

auto run_shape = [&](auto tag_m0) __attribute__((always_inline)) {
    constexpr int M0 = decltype(tag_m0)::value;
    const uint r_lo = start + m_off, r_hi = r_lo + m_rem;
    if constexpr (GATHER_BK > 0) {
        constexpr bool DUAL16 = (TIGHT == 2 && GATHER_BK == 16 && USE_ACT);
        constexpr int OP_M = DUAL16 ? 16 : M0;
        constexpr auto desc0 = rnax::matmul2d_descriptor(
            OP_M, 32, GATHER_BK, false, true, true, rnax::matmul2d_descriptor::mode::multiply_accumulate);
        rnax::matmul2d<desc0, metal::execution_simdgroup> op0;
        auto wCT = op0.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();

        if constexpr (USE_ACT) {
            auto aCT = op0.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            auto cT0 = op0.template get_destination_cooperative_tensor<
                rnax::strip_as_t<decltype(aCT)>, rnax::strip_as_t<decltype(wCT)>, float>();
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < cT0.get_capacity(); ++i) if (cT0.is_valid_element(i)) cT0[i] = 0.0f;

            const uint ao0 = rnax::a_group_off<0u, UP>(aCT, order, r_lo, r_hi, uint(K), uint(TOPK));
            const uint ao1 = rnax::a_group_off<4u, UP>(aCT, order, r_lo, r_hi, uint(K), uint(TOPK));
            uint ao2 = 0u, ao3 = 0u, ao4 = 0u, ao5 = 0u, ao6 = 0u, ao7 = 0u;
            if constexpr (GATHER_BK == 32) {
                ao2 = rnax::a_group_off<8u, UP>(aCT, order, r_lo, r_hi, uint(K), uint(TOPK));
                ao3 = rnax::a_group_off<12u, UP>(aCT, order, r_lo, r_hi, uint(K), uint(TOPK));
                if constexpr (M0 == 32) {
                    ao4 = rnax::a_group_off<16u, UP>(aCT, order, r_lo, r_hi, uint(K), uint(TOPK));
                    ao5 = rnax::a_group_off<20u, UP>(aCT, order, r_lo, r_hi, uint(K), uint(TOPK));
                    ao6 = rnax::a_group_off<24u, UP>(aCT, order, r_lo, r_hi, uint(K), uint(TOPK));
                    ao7 = rnax::a_group_off<28u, UP>(aCT, order, r_lo, r_hi, uint(K), uint(TOPK));
                }
            } else if constexpr (DUAL16) {
                if constexpr (M0 == 32) {
                    ao2 = rnax::a_group_off<0u, UP>(aCT, order, r_lo + 16u, r_hi, uint(K), uint(TOPK));
                    ao3 = rnax::a_group_off<4u, UP>(aCT, order, r_lo + 16u, r_hi, uint(K), uint(TOPK));
                }
            } else {
                if constexpr (M0 == 32) {
                    ao2 = rnax::a_group_off<8u, UP>(aCT, order, r_lo, r_hi, uint(K), uint(TOPK));
                    ao3 = rnax::a_group_off<12u, UP>(aCT, order, r_lo, r_hi, uint(K), uint(TOPK));
                }
            }

            auto run_mx_act = [&](thread auto& cT1_ref) __attribute__((always_inline)) {
            ulong ch_off = nt_ch_base * 584ul;
            uint sc_cur = reinterpret_cast<const device uint*>(chunk_buf + ch_off)[lane];
            uint4 w0_cur = chunk_buf[ch_off + 8ul + lane * 2u + 0u];
            uint4 w1_cur = chunk_buf[ch_off + 8ul + lane * 2u + 1u];

            for (uint ch = 0u; ch < N_CHUNKS; ++ch) {
                const uint bcode = sc_cur >> 27u, sbase = 96u + bcode;
                #pragma clang loop unroll(disable)
                for (uint r = 0u; r < 9u; ++r) {
                    const uint kt = ch * 9u + r;
                    uint e_u8 = sbase + (sc_cur & 7u);
                    sc_cur >>= 3u;
                    uint4 w0 = uint4(0u), w1 = uint4(0u);
                    if constexpr (TIGHT == 0 || GATHER_BK == 32) {
                        w0 = w0_cur; w1 = w1_cur;
                        if (r + 1u < 9u) {
                            const ulong wbn = ch_off + 8ul + ulong(r + 1u) * 64ul;
                            w0_cur = chunk_buf[wbn + lane * 2u + 0u];
                            w1_cur = chunk_buf[wbn + lane * 2u + 1u];
                        } else if (ch + 1u < N_CHUNKS) {
                            const ulong nco = ch_off + 584ul;
                            sc_cur = reinterpret_cast<const device uint*>(chunk_buf + nco)[lane];
                            w0_cur = chunk_buf[nco + 8ul + lane * 2u + 0u];
                            w1_cur = chunk_buf[nco + 8ul + lane * 2u + 1u];
                        }
                    }
                    if constexpr (!ALL_FIT) {
                        if (__builtin_expect(bcode >= 31u, 0)) {
                            const uint row_idx = UP
                                ? (((nt * 16u + n_base + ((k_slot & 1u) << 3)) << 1) | (k_slot >> 1))
                                : (nt * 32u + n_base + (k_slot << 3));
                            e_u8 = uint(raw_s[(ulong(expert) * ulong(N) + row_idx) * ulong(K >> 5) + kt]);
                        }
                    }
                    const ushort sm = ushort(e_u8 << 7u), sx8 = simd_shuffle_xor(sm, 8u);
                    const ushort s01a = hi_y ? sx8 : sm, s23a = hi_y ? sm : sx8;
                    const ushort s01b = simd_shuffle_xor(s01a, 1u), s23b = simd_shuffle_xor(s23a, 1u);
                    const bfloat bsc0 = as_type<bfloat>(hi_1 ? s01b : s01a), bsc1 = as_type<bfloat>(hi_1 ? s01a : s01b);
                    const bfloat bsc2 = as_type<bfloat>(hi_1 ? s23b : s23a), bsc3 = as_type<bfloat>(hi_1 ? s23a : s23b);

                    if constexpr (GATHER_BK == 32) {
                        rnax::load_act_bk32<M0>(aCT, x + kt * 32u, ao0, ao1, ao2, ao3, ao4, ao5, ao6, ao7);
                        vec<bfloat, 4> l0, h0, l1, h1, l2, h2, l3, h3;
                        rnax::hw_e4m3x8_bf(w0.xy, l0, h0); l0 *= bsc0; h0 *= bsc0;
                        rnax::hw_e4m3x8_bf(w0.zw, l1, h1); l1 *= bsc1; h1 *= bsc1;
                        rnax::hw_e4m3x8_bf(w1.xy, l2, h2); l2 *= bsc2; h2 *= bsc2;
                        rnax::hw_e4m3x8_bf(w1.zw, l3, h3); l3 *= bsc3; h3 *= bsc3;
                        #pragma clang loop unroll(full)
                        for (int j = 0; j < 4; ++j) {
                            wCT[j] = l0[j]; wCT[4+j] = l1[j]; wCT[8+j] = l2[j]; wCT[12+j] = l3[j];
                            wCT[16+j] = h0[j]; wCT[20+j] = h1[j]; wCT[24+j] = h2[j]; wCT[28+j] = h3[j];
                        }
                        op0.run(aCT, wCT, cT0);
                    } else {
                        const uint4 w0u = (TIGHT == 0) ? w0 : w0_cur;
                        const uint4 w1u = (TIGHT == 0) ? w1 : w1_cur;
                        if constexpr (DUAL16) {
                            rnax::load_act_bk16<16>(aCT, x + kt * 32u, ao0, ao1, 0u, 0u);
                        } else {
                            rnax::load_act_bk16<M0>(aCT, x + kt * 32u, ao0, ao1, ao2, ao3);
                        }
                        const vec<bfloat, 4> l0 = rnax::hw_e4m3x4_bf(as_type<uchar4>(w0u.x)) * bsc0;
                        const vec<bfloat, 4> l1 = rnax::hw_e4m3x4_bf(as_type<uchar4>(w0u.z)) * bsc1;
                        const vec<bfloat, 4> l2 = rnax::hw_e4m3x4_bf(as_type<uchar4>(w1u.x)) * bsc2;
                        const vec<bfloat, 4> l3 = rnax::hw_e4m3x4_bf(as_type<uchar4>(w1u.z)) * bsc3;
                        #pragma clang loop unroll(full)
                        for (int j = 0; j < 4; ++j) {
                            wCT[j] = l0[j]; wCT[4+j] = l1[j]; wCT[8+j] = l2[j]; wCT[12+j] = l3[j];
                        }
                        op0.run(aCT, wCT, cT0);
                        if constexpr (DUAL16 && M0 == 32) {
                            rnax::load_act_bk16<16>(aCT, x + kt * 32u, ao2, ao3, 0u, 0u);
                            op0.run(aCT, wCT, cT1_ref);
                        }
                        uint4 wh = uint4(w0u.y, w0u.w, w1u.y, w1u.w);
                        if constexpr (TIGHT >= 1) {
                            if (r + 1u < 9u) {
                                const ulong wbn = ch_off + 8ul + ulong(r + 1u) * 64ul;
                                w0_cur = chunk_buf[wbn + lane * 2u + 0u];
                                w1_cur = chunk_buf[wbn + lane * 2u + 1u];
                            } else if (ch + 1u < N_CHUNKS) {
                                const ulong nco = ch_off + 584ul;
                                sc_cur = reinterpret_cast<const device uint*>(chunk_buf + nco)[lane];
                                w0_cur = chunk_buf[nco + 8ul + lane * 2u + 0u];
                                w1_cur = chunk_buf[nco + 8ul + lane * 2u + 1u];
                            }
                        }
                        if constexpr (DUAL16) {
                            rnax::load_act_bk16<16>(aCT, x + kt * 32u + 16u, ao0, ao1, 0u, 0u);
                        } else {
                            rnax::load_act_bk16<M0>(aCT, x + kt * 32u + 16u, ao0, ao1, ao2, ao3);
                        }
                        const vec<bfloat, 4> h0 = rnax::hw_e4m3x4_bf(as_type<uchar4>(wh.x)) * bsc0;
                        const vec<bfloat, 4> h1 = rnax::hw_e4m3x4_bf(as_type<uchar4>(wh.y)) * bsc1;
                        const vec<bfloat, 4> h2 = rnax::hw_e4m3x4_bf(as_type<uchar4>(wh.z)) * bsc2;
                        const vec<bfloat, 4> h3 = rnax::hw_e4m3x4_bf(as_type<uchar4>(wh.w)) * bsc3;
                        #pragma clang loop unroll(full)
                        for (int j = 0; j < 4; ++j) {
                            wCT[j] = h0[j]; wCT[4+j] = h1[j]; wCT[8+j] = h2[j]; wCT[12+j] = h3[j];
                        }
                        op0.run(aCT, wCT, cT0);
                        if constexpr (DUAL16 && M0 == 32) {
                            rnax::load_act_bk16<16>(aCT, x + kt * 32u + 16u, ao2, ao3, 0u, 0u);
                            op0.run(aCT, wCT, cT1_ref);
                        }
                    }
                }
                ch_off += 584ul;
            }
            if constexpr (DUAL16) {
                rnax::store_ct<UP, TABLE, false, N>(cT0, r_lo, r_lo, r_hi, 1u, nt, 1.0f, caps, out);
                if constexpr (M0 == 32) {
                    rnax::store_ct<UP, TABLE, false, N>(cT1_ref, r_lo + 16u, r_lo, r_hi, 1u, nt, 1.0f, caps, out);
                }
            } else {
                rnax::store_ct<UP, TABLE, false, N>(cT0, r_lo, r_lo, r_hi, uint(M0 / 16), nt, 1.0f, caps, out);
            }
            };
            if constexpr (DUAL16 && M0 == 32) {
                auto cT1 = op0.template get_destination_cooperative_tensor<
                    rnax::strip_as_t<decltype(aCT)>, rnax::strip_as_t<decltype(wCT)>, float>();
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < cT1.get_capacity(); ++i) if (cT1.is_valid_element(i)) cT1[i] = 0.0f;
                run_mx_act(cT1);
            } else {
                int dummy_ct1 = 0;
                run_mx_act(dummy_ct1);
            }
        } else {
            const uint total_rows = uint(x_shape[0]);
            const uint base_row = (r_lo + uint(M0) <= total_rows) ? r_lo : (total_rows - uint(M0));
            metal::tensor<device bfloat, metal::extents<int, metal::dynamic_extent, metal::dynamic_extent>, metal::tensor_inline> tX0(
                const_cast<device bfloat*>(x + size_t(base_row) * uint(K)),
                metal::extents<int, metal::dynamic_extent, metal::dynamic_extent>(K, M0));
            auto sX0 = tX0.template slice<GATHER_BK, M0>(0, 0);
            auto cT0 = op0.template get_destination_cooperative_tensor<
                rnax::strip_as_t<decltype(sX0)>, rnax::strip_as_t<decltype(wCT)>, float>();
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < cT0.get_capacity(); ++i) if (cT0.is_valid_element(i)) cT0[i] = 0.0f;

            ulong ch_off = nt_ch_base * 584ul;
            uint sc_cur = reinterpret_cast<const device uint*>(chunk_buf + ch_off)[lane];
            uint4 w0_cur = chunk_buf[ch_off + 8ul + lane * 2u + 0u];
            uint4 w1_cur = chunk_buf[ch_off + 8ul + lane * 2u + 1u];

            for (uint ch = 0u; ch < N_CHUNKS; ++ch) {
                const uint bcode = sc_cur >> 27u, sbase = 96u + bcode;
                #pragma clang loop unroll(disable)
                for (uint r = 0u; r < 9u; ++r) {
                    const uint kt = ch * 9u + r;
                    uint e_u8 = sbase + (sc_cur & 7u);
                    sc_cur >>= 3u;
                    uint4 w0 = uint4(0u), w1 = uint4(0u);
                    if constexpr (TIGHT == 0 || GATHER_BK == 32) {
                        w0 = w0_cur; w1 = w1_cur;
                        if (r + 1u < 9u) {
                            const ulong wbn = ch_off + 8ul + ulong(r + 1u) * 64ul;
                            w0_cur = chunk_buf[wbn + lane * 2u + 0u];
                            w1_cur = chunk_buf[wbn + lane * 2u + 1u];
                        } else if (ch + 1u < N_CHUNKS) {
                            const ulong nco = ch_off + 584ul;
                            sc_cur = reinterpret_cast<const device uint*>(chunk_buf + nco)[lane];
                            w0_cur = chunk_buf[nco + 8ul + lane * 2u + 0u];
                            w1_cur = chunk_buf[nco + 8ul + lane * 2u + 1u];
                        }
                    }
                    if constexpr (!ALL_FIT) {
                        if (__builtin_expect(bcode >= 31u, 0)) {
                            const uint row_idx = nt * 32u + n_base + (k_slot << 3);
                            e_u8 = uint(raw_s[(ulong(expert) * ulong(N) + row_idx) * ulong(K >> 5) + kt]);
                        }
                    }
                    const ushort sm = ushort(e_u8 << 7u), sx8 = simd_shuffle_xor(sm, 8u);
                    const ushort s01a = hi_y ? sx8 : sm, s23a = hi_y ? sm : sx8;
                    const ushort s01b = simd_shuffle_xor(s01a, 1u), s23b = simd_shuffle_xor(s23a, 1u);
                    const bfloat bsc0 = as_type<bfloat>(hi_1 ? s01b : s01a), bsc1 = as_type<bfloat>(hi_1 ? s01a : s01b);
                    const bfloat bsc2 = as_type<bfloat>(hi_1 ? s23b : s23a), bsc3 = as_type<bfloat>(hi_1 ? s23a : s23b);

                    if constexpr (GATHER_BK == 32) {
                        vec<bfloat, 4> l0, h0, l1, h1, l2, h2, l3, h3;
                        rnax::hw_e4m3x8_bf(w0.xy, l0, h0); l0 *= bsc0; h0 *= bsc0;
                        rnax::hw_e4m3x8_bf(w0.zw, l1, h1); l1 *= bsc1; h1 *= bsc1;
                        rnax::hw_e4m3x8_bf(w1.xy, l2, h2); l2 *= bsc2; h2 *= bsc2;
                        rnax::hw_e4m3x8_bf(w1.zw, l3, h3); l3 *= bsc3; h3 *= bsc3;
                        #pragma clang loop unroll(full)
                        for (int j = 0; j < 4; ++j) {
                            wCT[j] = l0[j]; wCT[4+j] = l1[j]; wCT[8+j] = l2[j]; wCT[12+j] = l3[j];
                            wCT[16+j] = h0[j]; wCT[20+j] = h1[j]; wCT[24+j] = h2[j]; wCT[28+j] = h3[j];
                        }
                        auto sa0 = tX0.template slice<32, M0>(int(kt * 32u), 0);
                        op0.run(sa0, wCT, cT0);
                    } else {
                        const uint4 w0u = (TIGHT == 0) ? w0 : w0_cur;
                        const uint4 w1u = (TIGHT == 0) ? w1 : w1_cur;
                        const vec<bfloat, 4> l0 = rnax::hw_e4m3x4_bf(as_type<uchar4>(w0u.x)) * bsc0;
                        const vec<bfloat, 4> l1 = rnax::hw_e4m3x4_bf(as_type<uchar4>(w0u.z)) * bsc1;
                        const vec<bfloat, 4> l2 = rnax::hw_e4m3x4_bf(as_type<uchar4>(w1u.x)) * bsc2;
                        const vec<bfloat, 4> l3 = rnax::hw_e4m3x4_bf(as_type<uchar4>(w1u.z)) * bsc3;
                        #pragma clang loop unroll(full)
                        for (int j = 0; j < 4; ++j) {
                            wCT[j] = l0[j]; wCT[4+j] = l1[j]; wCT[8+j] = l2[j]; wCT[12+j] = l3[j];
                        }
                        auto sa0 = tX0.template slice<16, M0>(int(kt * 32u), 0);
                        op0.run(sa0, wCT, cT0);
                        uint4 wh = uint4(w0u.y, w0u.w, w1u.y, w1u.w);
                        if constexpr (TIGHT >= 1) {
                            if (r + 1u < 9u) {
                                const ulong wbn = ch_off + 8ul + ulong(r + 1u) * 64ul;
                                w0_cur = chunk_buf[wbn + lane * 2u + 0u];
                                w1_cur = chunk_buf[wbn + lane * 2u + 1u];
                            } else if (ch + 1u < N_CHUNKS) {
                                const ulong nco = ch_off + 584ul;
                                sc_cur = reinterpret_cast<const device uint*>(chunk_buf + nco)[lane];
                                w0_cur = chunk_buf[nco + 8ul + lane * 2u + 0u];
                                w1_cur = chunk_buf[nco + 8ul + lane * 2u + 1u];
                            }
                        }
                        const vec<bfloat, 4> h0 = rnax::hw_e4m3x4_bf(as_type<uchar4>(wh.x)) * bsc0;
                        const vec<bfloat, 4> h1 = rnax::hw_e4m3x4_bf(as_type<uchar4>(wh.y)) * bsc1;
                        const vec<bfloat, 4> h2 = rnax::hw_e4m3x4_bf(as_type<uchar4>(wh.z)) * bsc2;
                        const vec<bfloat, 4> h3 = rnax::hw_e4m3x4_bf(as_type<uchar4>(wh.w)) * bsc3;
                        #pragma clang loop unroll(full)
                        for (int j = 0; j < 4; ++j) {
                            wCT[j] = h0[j]; wCT[4+j] = h1[j]; wCT[8+j] = h2[j]; wCT[12+j] = h3[j];
                        }
                        auto sa1 = tX0.template slice<16, M0>(int(kt * 32u + 16u), 0);
                        op0.run(sa1, wCT, cT0);
                    }
                }
                ch_off += 584ul;
            }
            rnax::store_ct<UP, TABLE, false, N>(cT0, base_row, r_lo, r_hi, uint(M0 / 16), nt, 1.0f, caps, out);
        }
    } else {
    const uint total_rows = uint(x_shape[0]);
    constexpr int BK_EFF = BK64 ? 64 : 32;
    const uint base_row = (r_lo + uint(M0) <= total_rows) ? r_lo : (total_rows - uint(M0));
    metal::tensor<device bfloat, metal::extents<int, metal::dynamic_extent, metal::dynamic_extent>, metal::tensor_inline> tX0(
        const_cast<device bfloat*>(x + size_t(base_row) * uint(K)),
        metal::extents<int, metal::dynamic_extent, metal::dynamic_extent>(K, M0));
    constexpr auto desc0 = rnax::matmul2d_descriptor(
        M0, 32, BK_EFF, false, true, true, rnax::matmul2d_descriptor::mode::multiply_accumulate);
    rnax::matmul2d<desc0, metal::execution_simdgroup> op0;
    auto wCT = op0.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto sX0 = tX0.template slice<BK_EFF, M0>(0, 0);
    auto cT0 = op0.template get_destination_cooperative_tensor<
        rnax::strip_as_t<decltype(sX0)>, rnax::strip_as_t<decltype(wCT)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT0.get_capacity(); ++i) if (cT0.is_valid_element(i)) cT0[i] = 0.0f;

    ulong ch_off = nt_ch_base * 584ul;
    uint sc_cur = reinterpret_cast<const device uint*>(chunk_buf + ch_off)[lane];
    uint4 w0_cur = chunk_buf[ch_off + 8ul + lane * 2u + 0u];
    uint4 w1_cur = chunk_buf[ch_off + 8ul + lane * 2u + 1u];

    if constexpr (BK64) {
        constexpr uint N_K64 = uint(K / 64);
        uint r = 0u, ch = 0u;
        uint bcode = sc_cur >> 27u, sbase = 96u + bcode;
        #pragma clang loop unroll(disable)
        for (uint k64 = 0u; k64 < N_K64; ++k64) {
            #pragma clang loop unroll(full)
            for (uint half_k = 0u; half_k < 2u; ++half_k) {
                const uint kt = k64 * 2u + half_k;
                const uint4 w0 = w0_cur, w1 = w1_cur;
                uint e_u8 = sbase + (sc_cur & 7u);
                sc_cur >>= 3u;
                const uint bc_now = bcode;
                ++r;
                if (r < 9u) {
                    const ulong wbn = ch_off + 8ul + ulong(r) * 64ul;
                    w0_cur = chunk_buf[wbn + lane * 2u + 0u];
                    w1_cur = chunk_buf[wbn + lane * 2u + 1u];
                } else {
                    r = 0u;
                    ++ch;
                    ch_off += 584ul;
                    if (ch < N_CHUNKS) {
                        sc_cur = reinterpret_cast<const device uint*>(chunk_buf + ch_off)[lane];
                        bcode = sc_cur >> 27u; sbase = 96u + bcode;
                        w0_cur = chunk_buf[ch_off + 8ul + lane * 2u + 0u];
                        w1_cur = chunk_buf[ch_off + 8ul + lane * 2u + 1u];
                    }
                }
                if constexpr (!ALL_FIT) {
                    if (__builtin_expect(bc_now >= 31u, 0)) {
                        const uint row_idx = UP
                            ? (((nt * 16u + n_base + ((k_slot & 1u) << 3)) << 1) | (k_slot >> 1))
                            : (nt * 32u + n_base + (k_slot << 3));
                        e_u8 = uint(raw_s[(ulong(expert) * ulong(N) + row_idx) * ulong(K >> 5) + kt]);
                    }
                }
                const ushort sm = ushort(e_u8 << 7u), sx8 = simd_shuffle_xor(sm, 8u);
                const ushort s01a = hi_y ? sx8 : sm, s23a = hi_y ? sm : sx8;
                const ushort s01b = simd_shuffle_xor(s01a, 1u), s23b = simd_shuffle_xor(s23a, 1u);
                const bfloat bsc0 = as_type<bfloat>(hi_1 ? s01b : s01a), bsc1 = as_type<bfloat>(hi_1 ? s01a : s01b);
                const bfloat bsc2 = as_type<bfloat>(hi_1 ? s23b : s23a), bsc3 = as_type<bfloat>(hi_1 ? s23a : s23b);
                vec<bfloat, 4> l0, h0, l1, h1, l2, h2, l3, h3;
                rnax::hw_e4m3x8_bf(w0.xy, l0, h0); l0 *= bsc0; h0 *= bsc0;
                rnax::hw_e4m3x8_bf(w0.zw, l1, h1); l1 *= bsc1; h1 *= bsc1;
                rnax::hw_e4m3x8_bf(w1.xy, l2, h2); l2 *= bsc2; h2 *= bsc2;
                rnax::hw_e4m3x8_bf(w1.zw, l3, h3); l3 *= bsc3; h3 *= bsc3;
                const ushort base = ushort(half_k * 32u);
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    wCT[base + j] = l0[j]; wCT[base + 4 + j] = l1[j]; wCT[base + 8 + j] = l2[j]; wCT[base + 12 + j] = l3[j];
                    wCT[base + 16 + j] = h0[j]; wCT[base + 20 + j] = h1[j]; wCT[base + 24 + j] = h2[j]; wCT[base + 28 + j] = h3[j];
                }
            }
            auto s0 = tX0.template slice<64, M0>(int(k64 * 64u), 0);
            op0.run(s0, wCT, cT0);
        }
    } else {
        for (uint ch = 0u; ch < N_CHUNKS; ++ch) {
            const uint bcode = sc_cur >> 27u, sbase = 96u + bcode;

            if constexpr (INLINE_RAW) {
                #pragma clang loop unroll(disable)
                for (uint r = 0u; r < 9u; ++r) {
                    const uint kt = ch * 9u + r;
                    const uint4 w0 = w0_cur, w1 = w1_cur;
                    uint e_u8 = sbase + (sc_cur & 7u);
                    sc_cur >>= 3u;
                    if (r + 1u < 9u) {
                        const ulong wbn = ch_off + 8ul + ulong(r + 1u) * 64ul;
                        w0_cur = chunk_buf[wbn + lane * 2u + 0u];
                        w1_cur = chunk_buf[wbn + lane * 2u + 1u];
                    } else if (ch + 1u < N_CHUNKS) {
                        const ulong nco = ch_off + 584ul;
                        sc_cur = reinterpret_cast<const device uint*>(chunk_buf + nco)[lane];
                        w0_cur = chunk_buf[nco + 8ul + lane * 2u + 0u];
                        w1_cur = chunk_buf[nco + 8ul + lane * 2u + 1u];
                    }
                    if constexpr (!ALL_FIT) {
                        if (__builtin_expect(bcode >= 31u, 0)) {
                            const uint row_idx = UP
                                ? (((nt * 16u + n_base + ((k_slot & 1u) << 3)) << 1) | (k_slot >> 1))
                                : (nt * 32u + n_base + (k_slot << 3));
                            e_u8 = uint(raw_s[(ulong(expert) * ulong(N) + row_idx) * ulong(K >> 5) + kt]);
                        }
                    }
                    const ushort sm = ushort(e_u8 << 7u), sx8 = simd_shuffle_xor(sm, 8u);
                    const ushort s01a = hi_y ? sx8 : sm, s23a = hi_y ? sm : sx8;
                    const ushort s01b = simd_shuffle_xor(s01a, 1u), s23b = simd_shuffle_xor(s23a, 1u);
                    const bfloat bsc0 = as_type<bfloat>(hi_1 ? s01b : s01a), bsc1 = as_type<bfloat>(hi_1 ? s01a : s01b);
                    const bfloat bsc2 = as_type<bfloat>(hi_1 ? s23b : s23a), bsc3 = as_type<bfloat>(hi_1 ? s23a : s23b);

                    vec<bfloat, 4> l0, h0, l1, h1, l2, h2, l3, h3;
                    rnax::hw_e4m3x8_bf(w0.xy, l0, h0); l0 *= bsc0; h0 *= bsc0;
                    rnax::hw_e4m3x8_bf(w0.zw, l1, h1); l1 *= bsc1; h1 *= bsc1;
                    rnax::hw_e4m3x8_bf(w1.xy, l2, h2); l2 *= bsc2; h2 *= bsc2;
                    rnax::hw_e4m3x8_bf(w1.zw, l3, h3); l3 *= bsc3; h3 *= bsc3;
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j) {
                        wCT[j] = l0[j]; wCT[4+j] = l1[j]; wCT[8+j] = l2[j]; wCT[12+j] = l3[j];
                        wCT[16+j] = h0[j]; wCT[20+j] = h1[j]; wCT[24+j] = h2[j]; wCT[28+j] = h3[j];
                    }
                    auto s0 = tX0.template slice<32, M0>(int(kt * 32u), 0);
                    op0.run(s0, wCT, cT0);
                }
            } else if constexpr (FAST_DEQ) {
                auto run_mx_r = [&](auto tag_raw) {
                    constexpr bool DO_RAW = decltype(tag_raw)::value;
                    #pragma clang loop unroll(disable)
                    for (uint r = 0u; r < 9u; ++r) {
                        const uint kt = ch * 9u + r;
                        const uint4 w0 = w0_cur, w1 = w1_cur;
                        uint e_u8 = sbase + (sc_cur & 7u);
                        sc_cur >>= 3u;
                        if (r + 1u < 9u) {
                            const ulong wbn = ch_off + 8ul + ulong(r + 1u) * 64ul;
                            w0_cur = chunk_buf[wbn + lane * 2u + 0u];
                            w1_cur = chunk_buf[wbn + lane * 2u + 1u];
                        } else if (ch + 1u < N_CHUNKS) {
                            const ulong nco = ch_off + 584ul;
                            sc_cur = reinterpret_cast<const device uint*>(chunk_buf + nco)[lane];
                            w0_cur = chunk_buf[nco + 8ul + lane * 2u + 0u];
                            w1_cur = chunk_buf[nco + 8ul + lane * 2u + 1u];
                        }
                        if constexpr (DO_RAW) {
                            if (bcode >= 31u) {
                                const uint row_idx = UP
                                    ? (((nt * 16u + n_base + ((k_slot & 1u) << 3)) << 1) | (k_slot >> 1))
                                    : (nt * 32u + n_base + (k_slot << 3));
                                e_u8 = uint(raw_s[(ulong(expert) * ulong(N) + row_idx) * ulong(K >> 5) + kt]);
                            }
                        }
                        const ushort sm = ushort(e_u8 << 7u), sx8 = simd_shuffle_xor(sm, 8u);
                        const ushort s01a = hi_y ? sx8 : sm, s23a = hi_y ? sm : sx8;
                        const ushort s01b = simd_shuffle_xor(s01a, 1u), s23b = simd_shuffle_xor(s23a, 1u);
                        const bfloat bsc0 = as_type<bfloat>(hi_1 ? s01b : s01a), bsc1 = as_type<bfloat>(hi_1 ? s01a : s01b);
                        const bfloat bsc2 = as_type<bfloat>(hi_1 ? s23b : s23a), bsc3 = as_type<bfloat>(hi_1 ? s23a : s23b);

                        vec<bfloat, 4> l0, h0, l1, h1, l2, h2, l3, h3;
                        rnax::hw_e4m3x8_bf(w0.xy, l0, h0); l0 *= bsc0; h0 *= bsc0;
                        rnax::hw_e4m3x8_bf(w0.zw, l1, h1); l1 *= bsc1; h1 *= bsc1;
                        rnax::hw_e4m3x8_bf(w1.xy, l2, h2); l2 *= bsc2; h2 *= bsc2;
                        rnax::hw_e4m3x8_bf(w1.zw, l3, h3); l3 *= bsc3; h3 *= bsc3;
                        #pragma clang loop unroll(full)
                        for (int j = 0; j < 4; ++j) {
                            wCT[j] = l0[j]; wCT[4+j] = l1[j]; wCT[8+j] = l2[j]; wCT[12+j] = l3[j];
                            wCT[16+j] = h0[j]; wCT[20+j] = h1[j]; wCT[24+j] = h2[j]; wCT[28+j] = h3[j];
                        }
                        auto s0 = tX0.template slice<32, M0>(int(kt * 32u), 0);
                        op0.run(s0, wCT, cT0);
                    }
                };
                if constexpr (ALL_FIT) {
                    run_mx_r(metal::integral_constant<bool, false>{});
                } else if (__builtin_expect(!simd_any(bcode >= 31u), 1)) {
                    run_mx_r(metal::integral_constant<bool, false>{});
                } else {
                    run_mx_r(metal::integral_constant<bool, true>{});
                }
            } else {
                #pragma clang loop unroll(disable)
                for (uint r = 0u; r < 9u; ++r) {
                    const uint kt = ch * 9u + r;
                    const uint4 w0 = w0_cur, w1 = w1_cur;
                    uint e_u8 = sbase + (sc_cur & 7u);
                    sc_cur >>= 3u;
                    if (r + 1u < 9u) {
                        const ulong wbn = ch_off + 8ul + ulong(r + 1u) * 64ul;
                        w0_cur = chunk_buf[wbn + lane * 2u + 0u];
                        w1_cur = chunk_buf[wbn + lane * 2u + 1u];
                    } else if (ch + 1u < N_CHUNKS) {
                        const ulong nco = ch_off + 584ul;
                        sc_cur = reinterpret_cast<const device uint*>(chunk_buf + nco)[lane];
                        w0_cur = chunk_buf[nco + 8ul + lane * 2u + 0u];
                        w1_cur = chunk_buf[nco + 8ul + lane * 2u + 1u];
                    }
                    if constexpr (!ALL_FIT) {
                        if (__builtin_expect(bcode >= 31u, 0)) {
                            const uint row_idx = UP
                                ? (((nt * 16u + n_base + ((k_slot & 1u) << 3)) << 1) | (k_slot >> 1))
                                : (nt * 32u + n_base + (k_slot << 3));
                            e_u8 = uint(raw_s[(ulong(expert) * ulong(N) + row_idx) * ulong(K >> 5) + kt]);
                        }
                    }
                    const float sm = as_type<float>(e_u8 << 23u), sx8 = simd_shuffle_xor(sm, 8u);
                    const float s01a = hi_y ? sx8 : sm, s23a = hi_y ? sm : sx8;
                    const float s01b = simd_shuffle_xor(s01a, 1u), s23b = simd_shuffle_xor(s23a, 1u);
                    const bfloat bsc0 = bfloat(hi_1 ? s01b : s01a), bsc1 = bfloat(hi_1 ? s01a : s01b);
                    const bfloat bsc2 = bfloat(hi_1 ? s23b : s23a), bsc3 = bfloat(hi_1 ? s23a : s23b);

                    vec<bfloat, 4> l0, h0, l1, h1, l2, h2, l3, h3;
                    rnax::hw_e4m3x8_bf(w0.xy, l0, h0); l0 *= bsc0; h0 *= bsc0;
                    rnax::hw_e4m3x8_bf(w0.zw, l1, h1); l1 *= bsc1; h1 *= bsc1;
                    rnax::hw_e4m3x8_bf(w1.xy, l2, h2); l2 *= bsc2; h2 *= bsc2;
                    rnax::hw_e4m3x8_bf(w1.zw, l3, h3); l3 *= bsc3; h3 *= bsc3;
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j) {
                        wCT[j] = l0[j]; wCT[4+j] = l1[j]; wCT[8+j] = l2[j]; wCT[12+j] = l3[j];
                        wCT[16+j] = h0[j]; wCT[20+j] = h1[j]; wCT[24+j] = h2[j]; wCT[28+j] = h3[j];
                    }
                    auto s0 = tX0.template slice<32, M0>(int(kt * 32u), 0);
                    op0.run(s0, wCT, cT0);
                }
            }
            ch_off += 584ul;
        }
    }
    rnax::store_ct<UP, TABLE, false, N>(cT0, base_row, r_lo, r_hi, uint(M0 / 16), nt, 1.0f, caps, out);
    }
};
if (m_rem <= 16u) run_shape(metal::integral_constant<int, 16>{});
else              run_shape(metal::integral_constant<int, 32>{});
}
if constexpr (!COMPACT_GRID) {
    break;
} else {
    item += int(GRIDXY ? threadgroups_per_grid.y : threadgroups_per_grid.x);
    if (item >= (int(tiles_shape[0]) >> 2)) break;
}
}
"""#,
        header: activationHeader + "\n" + regNaxHeader)
}
