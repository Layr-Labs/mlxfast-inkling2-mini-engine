import MLX

/// Optional, request-owned device limit for a fixed-width exact verify graph.
public protocol CBv2MTPVerificationRowLimitProvider {
    func verificationRowLimit(for state: any CBv2MTPRequestState) -> MLXArray?
}

/// The target captures this lazy scalar while building one verification graph.
public enum CBv2MTPVerificationRowLimit {
    /// Per-graph holder of the current limit scalar. A model may replace the
    /// scalar while it builds the graph (monotone narrowing only): every kernel
    /// bound afterwards, including the acceptance packet, reads the narrowed
    /// scalar through a data dependency; kernels bound earlier keep the old one.
    public final class Box: @unchecked Sendable {
        public private(set) var array: MLXArray
        /// Model-private per-graph scratch (e.g. an accumulated device counter).
        public var scratch: MLXArray?
        /// Model-private per-graph visit counter.
        public var visits: Int = 0
        public init(_ array: MLXArray) { self.array = array }
        /// Replace the limit by a device scalar that is never larger than the current one.
        public func narrow(to next: MLXArray) { array = next }
    }

    /// The engine publishes an immutable graph reference without suspending;
    /// consumers only bind it as a kernel input on that same engine queue.
    public struct Value: @unchecked Sendable {
        public let box: Box
        public var array: MLXArray { box.array }
        public init(_ array: MLXArray) { self.box = Box(array) }
    }
    @TaskLocal public static var current: Value? = nil
}
