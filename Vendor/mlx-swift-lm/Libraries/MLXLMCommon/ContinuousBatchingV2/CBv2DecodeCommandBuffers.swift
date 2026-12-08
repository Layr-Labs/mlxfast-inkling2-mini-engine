import Foundation
import MLX

/// A model that evaluates plain decode steps (every row one token, no
/// speculative round) with larger Metal command buffers than MLX's per-device
/// defaults, so the CPU encodes further ahead of the GPU. Such steps keep few
/// and small temporaries alive per buffer; prefill chunks (which may decode
/// weight tiles) and speculative rounds keep MLX's defaults and their memory
/// unless the model also declares `speculativeCommandBufferLimits`.
public protocol CBv2DecodeCommandBufferLimitsProviding: AnyObject {
    var decodeCommandBufferLimits: GPU.CommandBufferLimits? { get }
    /// Limits for speculative (MTP) rounds whose rows each carry at most
    /// `EngineLoopV2.speculativeCommandBufferRowTokens` tokens (decode and
    /// verification rows, or a prompt chunk that short); rounds with a longer
    /// row use `prefillCommandBufferLimits`.
    var speculativeCommandBufferLimits: GPU.CommandBufferLimits? { get }
    /// Limits for prefill chunks (rows carrying more than one token on the
    /// non-speculative path, or more than `speculativeCommandBufferRowTokens`
    /// on the speculative path). Defaults to `decodeCommandBufferLimits`.
    var prefillCommandBufferLimits: GPU.CommandBufferLimits? { get }
}

extension CBv2DecodeCommandBufferLimitsProviding {
    public var speculativeCommandBufferLimits: GPU.CommandBufferLimits? { nil }
    public var prefillCommandBufferLimits: GPU.CommandBufferLimits? { decodeCommandBufferLimits }
}

extension EngineLoopV2 {
    /// Longest row of a speculative round that takes the speculative limits.
    static let speculativeCommandBufferRowTokens = 8

    /// Optional built-in default operation limit for speculative (MTP) command
    /// buffers when `DARKBLOOM_INKLING2_MTP_CB_OPS` is unset. Keep `nil` to
    /// inherit the model provider's `speculativeCommandBufferLimits` (400 ops
    /// on Inkling 2), or set to a positive integer (e.g. 400, 800, 2000) to
    /// pin a tuned value across benchmarks.
    static let defaultSpeculativeCommandBufferOperations: Int? = nil

    private enum SpeculativeCommandBufferOpsOverride {
        case useDefault
        case mlxDefaults
        case operations(Int)
    }

    /// Process-level override for speculative (MTP) command buffer op counts,
    /// read once from `DARKBLOOM_INKLING2_MTP_CB_OPS`.
    /// - Positive integer: `GPU.CommandBufferLimits(operations: N, megabytes: ...)`
    /// - `<= 0`: use MLX's per-device defaults (`nil`)
    /// - Unset / non-integer: fall back to `defaultSpeculativeCommandBufferOperations`
    ///   or the model provider's `speculativeCommandBufferLimits`.
    private static let envSpeculativeCommandBufferOps: SpeculativeCommandBufferOpsOverride = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MTP_CB_OPS"],
            let value = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines))
        else { return .useDefault }
        return value > 0 ? .operations(value) : .mlxDefaults
    }()

    /// Optional megabyte ceiling override for speculative command buffers
    /// (`DARKBLOOM_INKLING2_MTP_CB_MB`, default `1 << 20` so commits partition
    /// purely by operation count).
    private static let speculativeCommandBufferMegabytes: Int = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MTP_CB_MB"],
            let value = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
            value > 0
        else { return 1 << 20 }
        return value
    }()

    private static func resolvedSpeculativeCommandBufferLimits(
        provider: CBv2DecodeCommandBufferLimitsProviding
    ) -> GPU.CommandBufferLimits? {
        switch envSpeculativeCommandBufferOps {
        case .mlxDefaults:
            return nil
        case .operations(let operations):
            return GPU.CommandBufferLimits(
                operations: operations, megabytes: speculativeCommandBufferMegabytes)
        case .useDefault:
            if let operations = defaultSpeculativeCommandBufferOperations {
                guard provider.speculativeCommandBufferLimits != nil else { return nil }
                return GPU.CommandBufferLimits(
                    operations: operations, megabytes: speculativeCommandBufferMegabytes)
            }
            return provider.speculativeCommandBufferLimits
        }
    }

    /// Runs one step's graph construction and evaluation with the model's
    /// decode command-buffer limits when `plan` is a plain decode step, its
    /// speculative limits when `plan` is a speculative round whose rows each
    /// carry at most `speculativeCommandBufferRowTokens` tokens, or its
    /// prefill limits for prompt chunks.
    func withDecodeCommandBuffers<R>(
        _ plan: CBv2StepPlan, speculative: Bool = false, _ body: () throws -> R
    ) rethrows -> R {
        guard let provider = model as? CBv2DecodeCommandBufferLimitsProviding,
            !plan.assignments.isEmpty
        else { return try body() }
        let limits: GPU.CommandBufferLimits?
        if speculative {
            limits =
                plan.assignments.allSatisfy({
                    $0.numTokens <= Self.speculativeCommandBufferRowTokens
                })
                ? Self.resolvedSpeculativeCommandBufferLimits(provider: provider)
                : provider.prefillCommandBufferLimits
        } else {
            limits =
                plan.assignments.allSatisfy({ $0.numTokens == 1 })
                ? provider.decodeCommandBufferLimits
                : provider.prefillCommandBufferLimits
        }
        guard let limits else { return try body() }
        return try GPU.withCommandBufferLimits(limits, body)
    }

    /// Runs a standalone speculative submission (such as a pre-launched MTP
    /// draft block) under the model's speculative command-buffer limits.
    func withSpeculativeCommandBuffers<R>(_ body: () throws -> R) rethrows -> R {
        guard let provider = model as? CBv2DecodeCommandBufferLimitsProviding,
            let limits = Self.resolvedSpeculativeCommandBufferLimits(provider: provider)
        else { return try body() }
        return try GPU.withCommandBufferLimits(limits, body)
    }
}
