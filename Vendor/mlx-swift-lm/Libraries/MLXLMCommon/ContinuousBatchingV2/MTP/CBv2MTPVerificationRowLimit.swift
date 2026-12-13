import MLX

/// Optional, request-owned device limit for a fixed-width exact verify graph.
public protocol CBv2MTPVerificationRowLimitProvider {
    func verificationRowLimit(for state: any CBv2MTPRequestState) -> MLXArray?
}

/// One decision per preview consumed by a successor. Values are stable for
/// the paired observer. No output or shared counter on the engine path.
package enum CBv2LookupCheck: UInt64 {
    case adopted = 0, partial = 1, plan = 2, ids = 3, owner = 4, slice = 5
    case pages = 6, fence = 7, offset = 8, mask = 9, adoptedWithDrift = 10, router = 11

    @inline(__always) package func report() {
        // Paired observer hook.
    }
}

/// A privately evaluated target prefix. Only the actual lookup verify may use it.
package protocol CBv2MTPLookupPrefix: AnyObject, Sendable {
    var roots: [MLXArray] { get }
    func publishReuseEdges()
    var decision: CBv2LookupCheck { get }
}

package protocol CBv2LookupWorkspace: AnyObject {}

package protocol CBv2MTPLookupProjecting {
    func warmLookup(history: CBv2LookupHistory)
    func takeLookupWorkspace() -> (any CBv2LookupWorkspace)?
    func returnLookupWorkspace()
    func lookupPrefix(ids: [Int32], history: CBv2LookupHistory, state: any CBv2MTPRequestState,
                      workspace: any CBv2LookupWorkspace) -> (any CBv2MTPLookupPrefix)?
}

// Keep this off the hot live-row scalar read in every layer. Like that
// scalar, the prefix is scoped to synchronous graph construction.
package enum CBv2MTPLookupScope {
    @TaskLocal package static var current: (any CBv2MTPLookupPrefix)?

    @inline(__always) static func withPrefix<T>(
        _ prefix: (any CBv2MTPLookupPrefix)?, _ body: () throws -> T
    ) rethrows -> T {
        guard let prefix else { return try body() }
        defer { prefix.decision.report() }
        return try $current.withValue(prefix, operation: body)
    }
}

/// The target captures this lazy scalar while building one verification graph.
public enum CBv2MTPVerificationRowLimit {
    /// The engine publishes an immutable graph reference without suspending;
    /// consumers only bind it as a kernel input on that same engine queue.
    public struct Value: @unchecked Sendable {
        public let array: MLXArray
        public init(_ array: MLXArray) { self.array = array }
    }
    @TaskLocal public static var current: Value? = nil
}
