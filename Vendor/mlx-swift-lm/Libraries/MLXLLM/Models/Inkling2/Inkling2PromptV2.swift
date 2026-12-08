import Foundation
import MLX

/// The M5 prompt kernels of ArthurOstapenko's public submission 6d6a5374 (`Inkling2PromptV2*`),
/// kept next to this tree's own prompt and decode kernels. They run only in a prompt forward on a
/// GPU with neural accelerators; decode steps and verify windows never reach them.
enum Inkling2PromptV2 {
    /// `DARKBLOOM_INKLING2_PROMPT_V2=0` uses this tree's own prompt kernels.
    static let enabled: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PROMPT_V2"] != "0"

    static var active: Bool {
        enabled && !Inkling2RowExact.active && Inkling2PrefillStep.active
            && Inkling2PagedAttention.neuralAcceleratorsAvailable
    }
}
