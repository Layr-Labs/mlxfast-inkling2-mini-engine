import Cmlx
import Foundation
import MLX

/// Keeps a loaded model's buffers in Metal's residency set from load on.
///
/// `EngineV2` raises the wired limit when an engine is built. A forward that runs without an engine
/// (the stepper's prompt pass) had no limit, so its first command buffer had to make every weight
/// buffer resident again after each idle period.
public enum CBv2WiredWeights {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var applied = false

    /// `DARKBLOOM_CBV2_WIRE_WEIGHTS`: 1 (default) wires what is allocated now, 2 up to 48 GiB,
    /// 0 leaves the limit alone.
    static let mode: Int =
        ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_WIRE_WEIGHTS"].flatMap { Int($0) } ?? 1

    /// Call once a model's weights are in memory. The limit covers the memory active now, at most
    /// min(48 GiB, 80 % of the recommended working set), so later buffers stay outside the set.
    /// It never lowers a limit that is already higher.
    public static func wireLoadedWeights() {
        lock.lock()
        defer { lock.unlock() }
        guard mode > 0, !applied, Device.defaultDevice().deviceType == .gpu else { return }
        applied = true
        let recommended = GPU.deviceInfo().maxRecommendedWorkingSetSize
        guard recommended > 0 else { return }
        let ceiling = UInt64(48) * 1024 * 1024 * 1024
        let fraction = UInt64(Double(recommended) * 0.80)
        let bound = min(ceiling, fraction)
        let active = UInt64(max(0, Memory.activeMemory))
        let desired = mode == 1 ? min(bound, active) : bound
        guard desired > 0 else { return }
        var previous: size_t = 0
        let status = mlx_set_wired_limit(&previous, size_t(desired))
        if status == 0, previous > size_t(desired) {
            var ignored: size_t = 0
            _ = mlx_set_wired_limit(&ignored, previous)
        }
    }
}
