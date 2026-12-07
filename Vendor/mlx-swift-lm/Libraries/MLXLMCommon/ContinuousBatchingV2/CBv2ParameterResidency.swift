// Copyright © 2026 Eigen Labs.
//
// Process-lifetime GPU residency (public-API `asMTLBuffer(device:noCopy: true)`)
// and P-core audio work-interval scheduling hint for CBv2 engine steps.

import Darwin
import Foundation
import MLX
import Metal
import os

/// A steppable model or drafter whose parameter buffers stay resident for the
/// life of the process. `residentParameterKey` names the storage, not the
/// wrapper, so adapters rebuilt per engine share one registration.
public protocol CBv2ResidentParametersProviding: AnyObject {
    var residentParameterKey: ObjectIdentifier { get }
    /// Evaluated parameter arrays. Unevaluated arrays are skipped.
    func residentParameterArrays() -> [MLXArray]
}

/// A steppable model or drafter that pre-compiles its multi-row Metal pipelines
/// (`R = 1..8` and drafter kernels) during untimed engine init so pipeline
/// compilation never lands inside the first timed rounds.
public protocol CBv2KernelPrewarming: AnyObject {
    func prewarmVerifyPipelines()
}

/// Pins large contiguous parameter buffers into committed Metal residency sets
/// and locks them in RAM (`mlock`) via MLX's public `asMTLBuffer(device:noCopy:)`
/// API (no private C shim needed). `CBV2_PARAMETER_RESIDENCY=0` disables it.
public enum CBv2ParameterResidency {
    static let enabled =
        ProcessInfo.processInfo.environment["CBV2_PARAMETER_RESIDENCY"] != "0"

    private final class Registration: @unchecked Sendable {
        let arrays: [MLXArray]
        let buffers: [any MTLBuffer]
        let sets: [AnyObject]
        init(arrays: [MLXArray], buffers: [any MTLBuffer], sets: [AnyObject]) {
            self.arrays = arrays
            self.buffers = buffers
            self.sets = sets
        }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var registrations: [ObjectIdentifier: Registration] = [:]
    private static let queue = DispatchQueue(
        label: "cbv2.parameter.residency", qos: .userInitiated)

    public static func prepare(_ owners: [AnyObject]) {
        guard enabled else { return }
        guard #available(macOS 15.0, iOS 18.0, *) else { return }
        for owner in owners {
            guard let provider = owner as? any CBv2ResidentParametersProviding else { continue }
            let key = provider.residentParameterKey
            let existing = lock.withLock { registrations[key] }
            if let existing {
                let sets = existing.sets
                queue.async {
                    for set in sets { (set as! any MTLResidencySet).requestResidency() }
                }
                continue
            }
            guard let registration = register(provider.residentParameterArrays()) else {
                continue
            }
            lock.withLock { registrations[key] = registration }
        }
    }

    static let prewarmEnabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_PREWARM"] != "0"

    public static func prewarm(_ owners: [AnyObject]) {
        guard prewarmEnabled else { return }
        for owner in owners {
            (owner as? any CBv2KernelPrewarming)?.prewarmVerifyPipelines()
        }
    }

    @available(macOS 15.0, iOS 18.0, *)
    private static func register(_ arrays: [MLXArray]) -> Registration? {
        guard let device = MTLCreateSystemDefaultDevice() else { return nil }
        let pageSize = Int(getpagesize())
        let minBytes = max(pageSize * 4, 65_536)
        let cap = max(Int(device.recommendedMaxWorkingSetSize / 20), 64 << 20)
        var seenPtrs = Set<UnsafeMutableRawPointer>()
        var groups: [[any MTLBuffer]] = [[]]
        var allBuffers: [any MTLBuffer] = []
        var groupBytes = 0
        var kept: [MLXArray] = []
        for array in arrays {
            let nbytes = array.nbytes
            guard array.size > 0, nbytes >= minBytes, nbytes % pageSize == 0 else { continue }
            guard let buffer = array.asMTLBuffer(device: device, noCopy: true),
                buffer.length >= nbytes, buffer.heap == nil,
                buffer.storageMode == .shared
            else { continue }
            let ptr = buffer.contents()
            guard seenPtrs.insert(ptr).inserted else { continue }
            kept.append(array)
            allBuffers.append(buffer)
            if groupBytes + buffer.length > cap, !groups[groups.count - 1].isEmpty {
                groups.append([])
                groupBytes = 0
            }
            groups[groups.count - 1].append(buffer)
            groupBytes += buffer.length
        }
        guard !kept.isEmpty else { return nil }
        var sets: [any MTLResidencySet] = []
        for group in groups where !group.isEmpty {
            let descriptor = MTLResidencySetDescriptor()
            descriptor.initialCapacity = group.count
            guard let set = try? device.makeResidencySet(descriptor: descriptor) else { break }
            for buffer in group {
                set.addAllocation(buffer)
                _ = mlock(buffer.contents(), buffer.length)
            }
            set.commit()
            set.requestResidency()
            sets.append(set)
        }
        guard !sets.isEmpty else { return nil }
        return Registration(arrays: kept, buffers: allBuffers, sets: sets.map { $0 as AnyObject })
    }
}

// MARK: - Engine work interval

/// Keeps each round's host work (finalize + next graph build) on a performance core
/// via macOS's public `AudioWorkIntervalCreate`. `CBV2_ENGINE_WORK_INTERVAL=0` disables it.
final class CBv2EngineWorkInterval: @unchecked Sendable {
    static let enabled: Bool = {
        let value = ProcessInfo.processInfo.environment["CBV2_ENGINE_WORK_INTERVAL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(value ?? "")
    }()

    private static let deadlineTicks: UInt64 = {
        var info = mach_timebase_info_data_t()
        guard mach_timebase_info(&info) == KERN_SUCCESS, info.numer > 0 else { return 96_000 }
        return 4_000_000 * UInt64(info.denom) / UInt64(info.numer)
    }()

    private typealias Create =
        @convention(c) (UnsafePointer<CChar>, UInt32, UnsafeMutableRawPointer?) ->
        UnsafeMutableRawPointer?

    private static let create: Create? = {
        guard enabled else { return nil }
        _ = dlopen("/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox", RTLD_NOW)
        guard let symbol = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "AudioWorkIntervalCreate")
        else { return nil }
        return unsafeBitCast(symbol, to: Create.self)
    }()

    private static let machAbsoluteClock: UInt32 = 32

    private let interval: WorkGroup?
    private var token: WorkGroup.JoinToken?
    private var joinedThread: pthread_t?
    private var started = false

    init() {
        interval = Self.create
            .flatMap { $0("com.eigen.cbv2.engine", Self.machAbsoluteClock, nil) }
            .map { Unmanaged<WorkGroup>.fromOpaque($0).takeRetainedValue() }
    }

    func stepBegan() -> Bool {
        guard let interval, token == nil else { return false }
        token = interval.join()
        joinedThread = pthread_self()
        return true
    }

    func hostWorkBegan() {
        guard let interval, token != nil, !started, let joinedThread,
            pthread_equal(joinedThread, pthread_self()) != 0
        else { return }
        let now = mach_absolute_time()
        interval.start(at: now, deadline: now &+ Self.deadlineTicks)
        started = true
    }

    func stepEnded() {
        guard let interval, let token else { return }
        if started {
            interval.finish()
            started = false
        }
        interval.leave(token: token)
        self.token = nil
        joinedThread = nil
    }
}
