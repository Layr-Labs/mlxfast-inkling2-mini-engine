// Inkling2SiblingVerify.swift
//
// Zero-overhead exact expected-throughput Bayes W = 3 Root-Fork ([root, T0, A0])
// planning configuration, GPU constants, and post-attention residual sibling fixup.

import Foundation
import MLX
import MLXFast
import MLXLMCommon
import os

/// Configuration and GPU helpers for exact `W = 3` Root-Fork (`[root, T0, A0]`) verification.
///
/// Geometry (`W = 3` always — zero `W = 4` verify rows):
///   - Row 0: `root` at `qstart`
///   - Row 1: `T0` (DSpark depth-0 top-1) at `qstart + 1`, conditioned on `[..., root]`
///   - Row 2:
///     * `sibFlag == 0`: `T1` (DSpark depth-1 top-1) at `qstart + 2`, conditioned on `[..., root, T0]`
///     * `sibFlag == 1`: `A0` (DSpark depth-0 top-2) at `qstart + 1`, conditioned on `[..., root]`
///
/// Exact Bayes policy (computed on GPU in `rowSkipTopKKernel`, zero extra host sync):
///   - Swap (`W = 3` chain -> `W = 3` root-fork): when `rc == 3` and
///     `p_alt0 > swapScale * (p0 * p1) && p_alt0 >= swapThreshold`.
///   - Upgrade (`W = 2` `[root, T0]` -> `W = 3` root-fork): when `rc == 2` and
///     `p_alt0 >= upgradeThreshold`.
///   - Optional `W = 1 -> W = 3` upgrade: when `rc == 1` and `p0 + p_alt0 >= w1SumThreshold`.
enum Inkling2SiblingVerify {
    private static func parseBoolDefaultOn(_ name: String) -> Bool {
        guard let raw = ProcessInfo.processInfo.environment[name]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return true }
        return !["0", "false", "off", "no"].contains(raw)
    }

    private static func parseBoolDefaultOff(_ name: String) -> Bool {
        guard let raw = ProcessInfo.processInfo.environment[name]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return false }
        return ["1", "true", "on", "yes"].contains(raw)
    }

    private static func parseFloat(_ name: String) -> Float? {
        guard let raw = ProcessInfo.processInfo.environment[name],
            let v = Float(raw.trimmingCharacters(in: .whitespacesAndNewlines)), v.isFinite
        else { return nil }
        return v
    }

    /// `DARKBLOOM_INKLING2_SIBLING_FORK=0` disables root-fork verification (default ON).
    static let enabled: Bool = parseBoolDefaultOn("DARKBLOOM_INKLING2_SIBLING_FORK") && Inkling2RowSkip.enabled

    /// Stress-test toggle: forces `sibFlag = 1` on every DSpark `W = 3` round (`T_up = T_swap = scale = w1 = 0`).
    static let forceAll: Bool = parseBoolDefaultOff("DARKBLOOM_INKLING2_SIB_FORCE")

    /// Upgrade threshold (`W = 2 -> W = 3` root-fork when `p_alt0 >= upgradeThreshold`).
    static let upgradeThreshold: Float =
        forceAll ? 0.0 : (parseFloat("DARKBLOOM_INKLING2_SIB_UP_T") ?? 0.26)

    /// Minimum `p_alt0` to swap `W = 3` chain -> `W = 3` root-fork (`p_alt0 > swapScale * cumP && p_alt0 >= swapThreshold`).
    static let swapThreshold: Float =
        forceAll ? 0.0 : (parseFloat("DARKBLOOM_INKLING2_SIB_SWAP_T") ?? 0.14)

    /// Calibration multiplier on `cumP = p0 * p1` in the swap comparison `p_alt0 > swapScale * cumP`.
    static let swapScale: Float =
        forceAll ? -1.0 : (parseFloat("DARKBLOOM_INKLING2_SIB_SWAP_SCALE") ?? 1.0)

    /// Optional `W = 1 -> W = 3` root-fork upgrade threshold on `p0 + p_alt0` (`>= 1.0` disables).
    static let w1SumThreshold: Float =
        forceAll ? 0.0 : (parseFloat("DARKBLOOM_INKLING2_SIB_W1_SUM_T") ?? 1.0)

    private final class Constants: @unchecked Sendable {
        let zeroFlag: MLXArray
        let params: MLXArray
        init() {
            zeroFlag = MLXArray([Int32(0)])
            params = MLXArray([
                Inkling2SiblingVerify.upgradeThreshold,
                Inkling2SiblingVerify.swapThreshold,
                Inkling2SiblingVerify.swapScale,
                Inkling2SiblingVerify.w1SumThreshold,
            ])
            eval(zeroFlag, params)
        }
    }
    private static let constants = Constants()

    static var zeroFlag: MLXArray { constants.zeroFlag }
    static var params: MLXArray { constants.params }

    /// Active GPU sibling flag (`[1]` int32, `0` or `1`) bound during a `W = 3` verify forward, or `nil`.
    static var currentFlag: MLXArray? {
        enabled ? CBv2MTPSiblingFork.current?.array : nil
    }

    /// Maximum KV position supported by fused-prep/fused8 decode attention (`16 * 128 = 2048`).
    static let maxSupportedPosition: Int =
        Inkling2PagedAttention.fusedMaximumPartitions * Inkling2PagedAttention.partitionTokens - 4

    // MARK: Post-Attention Residual Fixup Kernel

    /// Fixes row 2's post-attention short-convolution residual when `sibFlag[0] != 0`.
    ///
    /// `Inkling2BytesProjection.oProjPostAttnConv` already computed and captured the exact
    /// unconvolved output projections in `an` (`[3, 3, H]` bf16):
    ///   - `an[0, 0, n] = x_{-2}`
    ///   - `an[0, 1, n] = x_{-1}`
    ///   - `an[0, 2, n] = x_0` (`root`)
    ///   - `an[2, 2, n] = x_2` (`A0`)
    /// On `sibFlag[0] == 0`, this kernel performs a pure `float4` copy of `[3, H]`.
    /// On `sibFlag[0] != 0`, rows 0 and 1 copy identically and row 2 recomputes the exact
    /// 4-tap convolution over `[x_{-2}, x_{-1}, x_0, x_2]` (0-ULP match with `oProjPostAttnConv`).
    private static let fixPostAttnResidualKernel = MLXFast.metalKernel(
        name: "inkling2_sib_fix_post_attn_res",
        inputNames: ["res", "an", "cw", "hid", "sibFlag"],
        outputNames: ["resOut"],
        source: """
        const int g = int(thread_position_in_grid.x);
        const int n0 = g * 4;
        if (n0 >= H) return;
        const int h4 = H / 4;
        const device float4* res4 = (const device float4*)res;
        device float4* out4 = (device float4*)resOut;
        out4[g] = res4[g];
        out4[h4 + g] = res4[h4 + g];
        if (sibFlag[0] == 0) {
            out4[2 * h4 + g] = res4[2 * h4 + g];
            return;
        }
        const float norm = 1.0f / metal::precise::sqrt(5.0f);
        const device float4* cw4 = (const device float4*)cw;
        float4 r2;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const int n = n0 + i;
            const float4 c4 = cw4[n];
            const bfloat h0 = an[0 * H + n];
            const bfloat h1 = an[1 * H + n];
            const bfloat h2 = an[2 * H + n];
            const bfloat h3 = an[8 * H + n];
            float acc = fma(float(h0), c4.x, 0.0f);
            acc = fma(float(h1), c4.y, acc);
            acc = fma(float(h2), c4.z, acc);
            const float now = float(h3);
            acc = fma(now, c4.w, acc);
            float y = (acc + now) * norm;
            if constexpr (RR) { y = float(static_cast<bfloat>(y)); }
            r2[i] = BOUNDARY ? y : (float(hid[2 * H + n]) + y);
        }
        out4[2 * h4 + g] = r2;
        """,
        ensureRowContiguous: true)

    private struct FixKey: Hashable {
        let hidden: Int
        let boundary: Bool
        let referenceRounding: Bool
    }
    private static let lock = OSAllocatedUnfairLock()
    private nonisolated(unsafe) static var fixLaunches: [FixKey: MLXFast.MLXFastKernel.Launch] = [:]

    /// Applies the sibling-aware row-2 post-attention convolution fixup when `sibFlag` is bound
    /// on a `W = 3` (`b == 1, l == 3, capture == true`) verify step.
    @inline(__always)
    static func fixPostAttnResidual(
        residual: MLXArray, postAttnState: MLXArray, convWeight: MLXArray,
        hidden: MLXArray, hiddenSize h: Int, boundary: Bool, referenceRounding: Bool,
        sibFlag: MLXArray
    ) -> MLXArray {
        guard h % 4 == 0, residual.dtype == .float32, postAttnState.dtype == .bfloat16,
            convWeight.dtype == .float32, hidden.dtype == .bfloat16
        else { return residual }
        let key = FixKey(hidden: h, boundary: boundary, referenceRounding: referenceRounding)
        let launch: MLXFast.MLXFastKernel.Launch = lock.withLockUnchecked {
            if let cached = fixLaunches[key] { return cached }
            let n4 = h / 4
            let gridX = ((n4 + 63) / 64) * 64
            let made = fixPostAttnResidualKernel.prepare(
                template: [("H", h), ("BOUNDARY", boundary), ("RR", referenceRounding)],
                grid: (gridX, 1, 1), threadGroup: (64, 1, 1),
                outputShapes: [[3, h]], outputDTypes: [.float32])
            fixLaunches[key] = made
            return made
        }
        return launch([residual, postAttnState, convWeight, hidden, sibFlag])[0]
    }
}

// MARK: - Frontier (pre-W20) compatibility surface
//
// The current frontier tree also drives sibling verification through these
// members. They are thin aliases over the W20 carriers so both code paths
// share one device flag and one set of constants.

extension Inkling2SiblingVerify {
    /// Minimum `p(d0_top2)` required to fork slot 2 to `d0_top2` when `p2 > p1 * p_step1`.
    public static let minSecondProb: Float = {
        if let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_SIBLING_MIN_P"],
           let v = Float(raw), v.isFinite
        {
            return v
        }
        return 0.15
    }()

    public static func withFlag<T>(_ f: MLXArray?, _ body: () throws -> T) rethrows -> T {
        try CBv2MTPSiblingVerifyFlag.$current.withValue(f.map { .init($0) }, operation: body)
    }

    static var current: MLXArray? {
        CBv2MTPSiblingVerifyFlag.current?.array
    }

    static var zero: MLXArray { zeroFlag }
}
