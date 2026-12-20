internal import AemiKernel
internal import AemiKernels

#if canImport(Darwin)
    internal import Darwin
#elseif canImport(Glibc)
    internal import Glibc
#elseif canImport(Musl)
    internal import Musl
#endif

/// Deterministic 2-round globally-permuted block-Hadamard orthogonal transform (`R = H_B D_1 P_1 H_B D_0 P_0`).
///
/// Works for any dimension `d` that is a positive multiple of 8 up to ``maxDimension`` (`16_384`)
/// with zero power-of-2 padding. Putting a global Fisher-Yates permutation before every block
/// Walsh-Hadamard stage guarantees order-invariance on importance-ordered (Matryoshka/MRL) embeddings
/// and mixes across block boundaries in two rounds. Bit-identical across arm64, x86-64, and scalar.
public struct BlockHadamardRotation: Sendable, Equatable {
    /// Maximum supported dimensionality (guards signed 32-bit gather offsets and keeps memory bounded).
    public static let maxDimension = 16_384
    /// Default frozen seed for v1 wire-format determinism.
    public static let defaultSeed: UInt64 = 0x5451_524F_5431_002A
    /// Fixed number of globally-permuted block-Hadamard rounds.
    public static let roundCount = 2

    /// Vector dimensionality `d` (multiple of 8).
    public let dimension: Int
    /// Largest power-of-two divisor of `dimension` (`>= 8`).
    public let blockSize: Int
    /// Orthonormalization scale `1 / sqrt(blockSize)`.
    public let invSqrtBlock: Float
    /// Frozen PRNG seed that generated this rotation.
    public let seed: UInt64
    private let perms: [[UInt32]]
    private let signs: [[Float]]
    private let invPerms: [[UInt32]]

    /// Builds the deterministic orthogonal rotation for `dimension` (multiple of 8, `<= 16_384`).
    public init(dimension: Int, seed: UInt64 = defaultSeed) throws(VectorQuantError) {
        guard dimension >= 8, dimension <= Self.maxDimension, dimension % 8 == 0 else {
            throw .invalidDimension(dimension)
        }
        self.dimension = dimension
        self.blockSize = dimension & -dimension
        self.invSqrtBlock = 1.0 / Float(self.blockSize).squareRoot()
        self.seed = seed

        var rng = SplitMix64(seed: seed)
        var builtSigns: [[Float]] = []
        var builtPerms: [[UInt32]] = []
        var builtInvPerms: [[UInt32]] = []
        builtSigns.reserveCapacity(Self.roundCount)
        builtPerms.reserveCapacity(Self.roundCount)
        builtInvPerms.reserveCapacity(Self.roundCount)

        for _ in 0 ..< Self.roundCount {
            let s: [Float] = (0 ..< dimension).map { _ in (rng.next() & 1) == 1 ? -1.0 : 1.0 }
            var p: [UInt32] = (0 ..< dimension).map { UInt32($0) }
            for i in stride(from: dimension - 1, through: 1, by: -1) {
                let j = Int(rng.next() % UInt64(i + 1))
                p.swapAt(i, j)
            }
            var invP = [UInt32](repeating: 0, count: dimension)
            for (dstIdx, srcIdx) in p.enumerated() { invP[Int(srcIdx)] = UInt32(dstIdx) }
            builtSigns.append(s)
            builtPerms.append(p)
            builtInvPerms.append(invP)
        }
        self.signs = builtSigns
        self.perms = builtPerms
        self.invPerms = builtInvPerms
    }

    /// Rotates `input` (`dimension` floats) and returns `R * input`.
    public func apply(_ input: [Float], backend: ExecutionBackend = .fastest) throws(VectorQuantError) -> [Float] {
        guard input.count == dimension else {
            throw .dimensionMismatch(expected: dimension, actual: input.count)
        }
        var dst = [Float](repeating: 0, count: dimension)
        var scratch = [Float](repeating: 0, count: dimension)
        applyScaled(from: input, scale: 1.0, into: &dst, scratch: &scratch, backend: backend)
        return dst
    }

    /// Rotates `src * scale` into `dst` using caller-owned `scratch` (zero allocation in hot loops).
    /// `src`, `dst`, and `scratch` must each have `count == dimension` and be distinct buffers.
    public func applyScaled(
        from src: [Float],
        scale: Float,
        into dst: inout [Float],
        scratch: inout [Float],
        backend: ExecutionBackend = .fastest
    ) {
        precondition(src.count == dimension && dst.count == dimension && scratch.count == dimension)
        let d = dimension
        let b = blockSize
        let inv = invSqrtBlock
        let kb: AemiKernels.Backend = (backend == .scalar) ? .scalar : .fastest

        let mode0: UInt32 = (scale == 1.0) ? 1 : 2
        let ok0 = src.withUnsafeBufferPointer { sp in
            perms[0]
                .withUnsafeBufferPointer { pp in
                    signs[0]
                        .withUnsafeBufferPointer { sgp in
                            scratch.withUnsafeMutableBufferPointer { dp in
                                unsafe AemiKernels.permuteScaleFloat(
                                    from: sp.baseAddress!,
                                    permutation: pp.baseAddress!,
                                    signs: sgp.baseAddress!,
                                    scale: (scale, mode0),
                                    into: dp.baseAddress!,
                                    count: d,
                                    backend: kb
                                )
                            }
                        }
                }
        }
        precondition(ok0, "BlockHadamardRotation: internal permutation invariant violated")
        applyWHTBlocks(&scratch, blockSize: b, invSqrt: inv, backend: kb)

        let ok1 = scratch.withUnsafeBufferPointer { sp in
            perms[1]
                .withUnsafeBufferPointer { pp in
                    signs[1]
                        .withUnsafeBufferPointer { sgp in
                            dst.withUnsafeMutableBufferPointer { dp in
                                unsafe AemiKernels.permuteScaleFloat(
                                    from: sp.baseAddress!,
                                    permutation: pp.baseAddress!,
                                    signs: sgp.baseAddress!,
                                    scale: (1.0, 1),
                                    into: dp.baseAddress!,
                                    count: d,
                                    backend: kb
                                )
                            }
                        }
                }
        }
        precondition(ok1, "BlockHadamardRotation: internal permutation invariant violated")
        applyWHTBlocks(&dst, blockSize: b, invSqrt: inv, backend: kb)
    }

    /// Applies the exact orthogonal inverse `R^T * input` (for value-cache reconstruction & orthogonality proofs).
    public func applyInverse(
        _ input: [Float],
        backend: ExecutionBackend = .fastest
    ) throws(VectorQuantError) -> [Float] {
        guard input.count == dimension else {
            throw .dimensionMismatch(expected: dimension, actual: input.count)
        }
        var cur = input
        var tmp = [Float](repeating: 0, count: dimension)
        let d = dimension
        let b = blockSize
        let inv = invSqrtBlock
        let kb: AemiKernels.Backend = (backend == .scalar) ? .scalar : .fastest

        for round in stride(from: Self.roundCount - 1, through: 0, by: -1) {
            applyWHTBlocks(&cur, blockSize: b, invSqrt: inv, backend: kb)
            for i in 0 ..< d { cur[i] *= signs[round][i] }
            let ok = cur.withUnsafeBufferPointer { sp in
                invPerms[round]
                    .withUnsafeBufferPointer { pp in
                        tmp.withUnsafeMutableBufferPointer { dp in
                            unsafe AemiKernels.permuteScaleFloat(
                                from: sp.baseAddress!,
                                permutation: pp.baseAddress!,
                                signs: nil,
                                scale: (1.0, 0),
                                into: dp.baseAddress!,
                                count: d,
                                backend: kb
                            )
                        }
                    }
            }
            precondition(ok, "BlockHadamardRotation: internal inverse permutation invariant violated")
            swap(&cur, &tmp)
        }
        return cur
    }

    private func applyWHTBlocks(
        _ buffer: inout [Float],
        blockSize: Int,
        invSqrt: Float,
        backend: AemiKernels.Backend
    ) {
        let d = dimension
        buffer.withUnsafeMutableBufferPointer { ptr in
            guard let base = ptr.baseAddress else { return }
            var offset = 0
            while offset < d {
                unsafe AemiKernels.whtBlockFloat(
                    base.advanced(by: offset),
                    block: blockSize,
                    invSqrtBlock: invSqrt,
                    backend: backend
                )
                offset += blockSize
            }
        }
    }
}
