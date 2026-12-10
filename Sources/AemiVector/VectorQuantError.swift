/// Selects SIMD-accelerated or scalar reference execution for differential verification.
public enum ExecutionBackend: Sendable, Equatable {
    case fastest
    case scalar
}

/// Typed errors thrown by `AemiVector` quantizers, rotations, indexes, and snapshots.
public enum VectorQuantError: Error, Sendable, Equatable {
    /// Dimension must be a positive multiple of 8 and at most ``BlockHadamardRotation/maxDimension``.
    case invalidDimension(Int)
    /// Bit width is not supported by the target component (expected 2, 3, or 4).
    case unsupportedBitWidth(Int)
    /// Supplied vector or flat buffer length does not match the configured dimension.
    case dimensionMismatch(expected: Int, actual: Int)
    /// Sample or input count is invalid for the operation (e.g., empty calibration sample).
    case invalidSampleCount(Int)
    /// Duplicate external identifier inserted into an ID-mapped index.
    case duplicateID(UInt64)
    /// Snapshot header, version, checksum, or payload bounds are invalid.
    case corruptedSnapshot(String)
}
