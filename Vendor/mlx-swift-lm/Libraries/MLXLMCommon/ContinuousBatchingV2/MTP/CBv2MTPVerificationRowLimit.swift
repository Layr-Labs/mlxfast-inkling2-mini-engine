import MLX

/// Optional, request-owned device limit for a fixed-width exact verify graph.
public protocol CBv2MTPVerificationRowLimitProvider {
    func verificationRowLimit(for state: any CBv2MTPRequestState) -> MLXArray?
}

/// Optional, request-owned speculative tree-mode provider (`int32[1]`: `0` = linear chain,
/// `1` = 4-node binary tree `[0=root, 1=A1(p=0), 2=A2(p=1), 3=B1(p=0)]`).
public protocol CBv2MTPVerificationTreeModeProvider {
    func verificationTreeMode(for state: any CBv2MTPRequestState) -> MLXArray?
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

/// Optional, request-owned speculative tree-mode scalar (`int32[1]`: `0` = linear chain,
/// `1` = 4-node binary tree `[0=root, 1=A1(p=0), 2=A2(p=1), 3=B1(p=0)]`) captured by
/// the target while building a fixed-width 4-node verification graph.
public enum CBv2MTPVerificationTreeMode {
    @TaskLocal public static var current: CBv2MTPVerificationRowLimit.Value? = nil
}
