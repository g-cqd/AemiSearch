internal import AemiKernel
internal import AemiKernels

#if canImport(Darwin)
    internal import Darwin
#elseif canImport(Glibc)
    internal import Glibc
#elseif canImport(Musl)
    internal import Musl
#endif

/// Search execution mode for ``TurboQuantIndex``.
public enum TurboQuantSearchMode: Sendable, Equatable {
    /// Full SIMD scan (`SMMLA` on ARMv8.6 `i8mm` / `vqtbl1q_u8` nibble-LUT on NEON / AVX2) with optional
    /// exact float32 rescore of the top shortlist (`rescoreFactor * k`).
    case full(rescoreFactor: Int = 4)
    /// Two-stage search: scans the 1-bit MSB sign plane first (`AemiKernels.turboQuantScanSign1`), then
    /// evaluates exact float32 scores (`AemiKernels.turboQuantRescoreFloat`) on the top shortlist.
    case staged(shortlistFactor: Int = 16)
}

/// One search result from ``TurboQuantIndex``.
public struct VectorSearchHit: Sendable, Hashable {
    public let id: UInt64
    public let score: Float

    public init(id: UInt64, score: Float) {
        self.id = id
        self.score = score
    }
}

/// In-memory 2-bit or 4-bit TurboQuant + Extended RaBitQ vector index with:
/// - 2-round globally-permuted block-Hadamard rotation (any multiple of 8 up to 16,384, zero padding),
/// - Exact finite-`d` `Beta((d-1)/2, (d-1)/2)` Lloyd-Max codebook,
/// - Unbiased RaBitQ length-renormalization (`||v|| / <u, x_hat>`),
/// - Optional corpus-centroid centering (crucial for anisotropic embeddings),
/// - ARMv8.6 `i8mm` `SMMLA` (`vm8`) and NEON/AVX2 nibble-LUT scoring + staged 1-bit sign-plane search,
/// - `u64` bitmask block-skipping, O(1) `swapRemove(id:)`, and CRC32C-verified binary snapshots.
public struct TurboQuantIndex: Sendable {
    static let blockVectors = 32
    static let vm8UnitBytes = 256

    public let dimension: Int
    public let bitWidth: Int
    public let rotation: BlockHadamardRotation
    public let codebook: BetaLloydMaxCodebook
    /// `true` when 4-bit codes are stored in ARMv8.6 `i8mm` `vm8` layout.
    public let usesVM8Layout: Bool
    /// `true` when the 1-bit MSB sign plane is maintained for `.staged` search (`false` saves ~20% RAM at 4-bit).
    public let hasSignPlane: Bool
    /// Optional corpus centroid subtracted prior to rotation/quantization (`nil` in uncentered online mode).
    public let centroid: [Float]?
    let centroidNormSquared: Float

    /// Number of byte-groups per vector (`dim / 2` for 4-bit, `dim / 4` for 2-bit).
    let groupCount: Int
    /// Bytes per vector in the 1-bit MSB sign plane (`dim / 8`).
    let signByteWidth: Int
    /// Blocked codes (`nBlocks * groupCount * 32` bytes) in sequential or `vm8` layout.
    var blockedCodes: [UInt8] = []
    /// Row-major 1-bit MSB sign plane (`count * signByteWidth` bytes, LSB-first per byte).
    var signCorpus: [UInt8] = []
    /// Per-vector popcount of 1-bits in `signCorpus`.
    var signPopcounts: [UInt16] = []
    /// Per-vector length-renormalization factor `||v|| / <u, x_hat>` (or `||v - c|| / <u, x_hat>`).
    var vectorScales: [Float] = []
    /// Per-vector `<v, centroid>` when centered (`0` when uncentered).
    var dotCentroid: [Float] = []
    /// External 64-bit IDs indexed by dense slot `0 ..< count`.
    var externalIDs: [UInt64] = []
    /// Reverse lookup `externalID -> denseSlot` for O(1) removal and duplicate checks.
    var idToSlot: [UInt64: Int] = [:]
    var nextAutoID: UInt64 = 0

    /// Number of indexed vectors.
    public var count: Int { externalIDs.count }
    /// `true` when the index has no vectors.
    public var isEmpty: Bool { externalIDs.isEmpty }
    /// Approximate in-memory footprint in bytes for quantized payload + metadata.
    public var memoryBytes: Int {
        blockedCodes.count + signCorpus.count + signPopcounts.count * 2
            + vectorScales.count * 4 + dotCentroid.count * 4 + externalIDs.count * 8
    }

    /// Creates an empty index (`bitWidth` must be `2` or `4`; `dimension` must be a multiple of 8).
    public init(
        dimension: Int,
        bitWidth: Int = 4,
        centroid: [Float]? = nil,
        seed: UInt64 = BlockHadamardRotation.defaultSeed,
        preferSMMLA: Bool = true,
        includeSignPlane: Bool = true
    ) throws(VectorQuantError) {
        guard bitWidth == 2 || bitWidth == 4 else { throw .unsupportedBitWidth(bitWidth) }
        if let c = centroid, c.count != dimension {
            throw .dimensionMismatch(expected: dimension, actual: c.count)
        }
        let rot = try BlockHadamardRotation(dimension: dimension, seed: seed)
        let cb = try BetaLloydMaxCodebook.make(bits: bitWidth, dimension: dimension)
        self.dimension = dimension
        self.bitWidth = bitWidth
        self.rotation = rot
        self.codebook = cb
        self.centroid = centroid
        self.centroidNormSquared = centroid.map { VectorMath.l2NormSquared($0) } ?? 0
        self.groupCount = (bitWidth == 4) ? (dimension / 2) : (dimension / 4)
        self.signByteWidth = dimension / 8
        self.usesVM8Layout = preferSMMLA && bitWidth == 4 && (self.groupCount % 8 == 0) && AemiKernels.hasI8MM
        self.hasSignPlane = includeSignPlane
    }

    /// Builds a populated index from `vectors` (`count` vectors of length `dimension`), computing the corpus
    /// centroid automatically when `centered == true`.
    public static func build(
        vectors: [[Float]],
        ids: [UInt64]? = nil,
        bitWidth: Int = 4,
        centered: Bool = true,
        seed: UInt64 = BlockHadamardRotation.defaultSeed,
        preferSMMLA: Bool = true,
        includeSignPlane: Bool = true
    ) throws(VectorQuantError) -> TurboQuantIndex {
        guard let first = vectors.first else { throw .invalidSampleCount(0) }
        let dim = first.count
        if let ids, ids.count != vectors.count {
            throw .dimensionMismatch(expected: vectors.count, actual: ids.count)
        }
        var centroid: [Float]?
        if centered {
            var c = [Float](repeating: 0, count: dim)
            for v in vectors {
                guard v.count == dim else { throw .dimensionMismatch(expected: dim, actual: v.count) }
                for i in 0 ..< dim { c[i] += v[i] }
            }
            let inv = 1.0 / Float(vectors.count)
            for i in 0 ..< dim { c[i] *= inv }
            centroid = c
        }
        var index = try TurboQuantIndex(
            dimension: dim,
            bitWidth: bitWidth,
            centroid: centroid,
            seed: seed,
            preferSMMLA: preferSMMLA,
            includeSignPlane: includeSignPlane
        )
        index.reserveCapacity(vectors.count)
        for (i, v) in vectors.enumerated() {
            try index.add(v, id: ids?[i])
        }
        return index
    }

    /// Pre-allocates storage for `capacity` total vectors.
    public mutating func reserveCapacity(_ capacity: Int) {
        let blocks = (capacity + Self.blockVectors - 1) / Self.blockVectors
        blockedCodes.reserveCapacity(blocks * groupCount * Self.blockVectors)
        if hasSignPlane {
            signCorpus.reserveCapacity(capacity * signByteWidth)
            signPopcounts.reserveCapacity(capacity)
        }
        vectorScales.reserveCapacity(capacity)
        dotCentroid.reserveCapacity(capacity)
        externalIDs.reserveCapacity(capacity)
        idToSlot.reserveCapacity(capacity)
    }

    /// Quantizes and appends one vector, assigning an auto-incrementing ID when `id == nil`.
    @discardableResult
    public mutating func add(_ vector: [Float], id: UInt64? = nil) throws(VectorQuantError) -> UInt64 {
        guard vector.count == dimension else {
            throw .dimensionMismatch(expected: dimension, actual: vector.count)
        }
        let assignedID: UInt64
        if let id {
            if idToSlot[id] != nil { throw .duplicateID(id) }
            assignedID = id
            if id >= nextAutoID { nextAutoID = id &+ 1 }
        } else {
            while idToSlot[nextAutoID] != nil { nextAutoID &+= 1 }
            assignedID = nextAutoID
            nextAutoID &+= 1
        }

        var residual = [Float](repeating: 0, count: dimension)
        var rotated = [Float](repeating: 0, count: dimension)
        var scratch = [Float](repeating: 0, count: dimension)
        encodeAndAppend(vector, id: assignedID, residual: &residual, rotated: &rotated, scratch: &scratch)
        return assignedID
    }

    /// Removes the vector with external `id` in O(dim) time via swap-with-last, returning `true` if removed.
    @discardableResult
    public mutating func remove(id: UInt64) -> Bool {
        guard let slot = idToSlot.removeValue(forKey: id) else { return false }
        let last = count - 1
        if slot != last {
            let movedID = externalIDs[last]
            externalIDs[slot] = movedID
            idToSlot[movedID] = slot
            vectorScales[slot] = vectorScales[last]
            dotCentroid[slot] = dotCentroid[last]
            if hasSignPlane {
                signPopcounts[slot] = signPopcounts[last]
                let srcSign = last * signByteWidth
                let dstSign = slot * signByteWidth
                for i in 0 ..< signByteWidth { signCorpus[dstSign + i] = signCorpus[srcSign + i] }
            }
            moveCodeLane(from: last, to: slot)
        }
        zeroCodeLane(at: last)
        externalIDs.removeLast()
        vectorScales.removeLast()
        dotCentroid.removeLast()
        if hasSignPlane {
            signPopcounts.removeLast()
            signCorpus.removeLast(signByteWidth)
        }
        let neededBlocks = (count + Self.blockVectors - 1) / Self.blockVectors
        let neededBytes = neededBlocks * groupCount * Self.blockVectors
        if blockedCodes.count > neededBytes {
            blockedCodes.removeLast(blockedCodes.count - neededBytes)
        }
        return true
    }

    /// Returns `true` if `id` is currently present in the index.
    public func contains(id: UInt64) -> Bool { idToSlot[id] != nil }

    private mutating func encodeAndAppend(
        _ vector: [Float],
        id: UInt64,
        residual: inout [Float],
        rotated: inout [Float],
        scratch: inout [Float]
    ) {
        let slot = count
        let d = dimension
        let dc: Float
        if let c = centroid {
            var dot: Float = 0
            for i in 0 ..< d {
                let v = vector[i]
                dot += v * c[i]
                residual[i] = v - c[i]
            }
            dc = dot
        } else {
            for i in 0 ..< d { residual[i] = vector[i] }
            dc = 0
        }

        let normSq = VectorMath.l2NormSquared(residual)
        let norm = normSq.squareRoot()
        let invNorm: Float = norm > 1e-12 ? (1.0 / norm) : 0

        let neededBlocks = (slot + 1 + Self.blockVectors - 1) / Self.blockVectors
        let neededBytes = neededBlocks * groupCount * Self.blockVectors
        if blockedCodes.count < neededBytes {
            blockedCodes.append(contentsOf: repeatElement(0, count: neededBytes - blockedCodes.count))
        }
        if hasSignPlane {
            signCorpus.append(contentsOf: repeatElement(0, count: signByteWidth))
        }

        var vecScale: Float = 0
        var signOnes: UInt16 = 0
        if norm > 1e-12 {
            rotation.applyScaled(from: residual, scale: invNorm, into: &rotated, scratch: &scratch)
            let cents = codebook.centroids
            let signBase = slot * signByteWidth
            var align: Float = 0
            var codes = [UInt8](repeating: 0, count: d)
            for i in 0 ..< d {
                let u = rotated[i]
                let code = codebook.encodeScalar(u)
                codes[i] = UInt8(code)
                align += u * cents[code]
                if hasSignPlane, u >= 0 {
                    signCorpus[signBase + (i >> 3)] |= UInt8(1 << (i & 7))
                    signOnes &+= 1
                }
            }
            vecScale = norm / max(align, 1e-6)
            writeCodeLane(slot: slot, codes: codes)
        }
        vectorScales.append(vecScale)
        dotCentroid.append(dc)
        if hasSignPlane { signPopcounts.append(signOnes) }
        externalIDs.append(id)
        idToSlot[id] = slot
    }

    @inline(__always)
    func codeOffset(block: Int, group: Int, lane: Int) -> Int {
        let blockBase = block * groupCount * Self.blockVectors
        if usesVM8Layout {
            return blockBase + (group >> 3) * Self.vm8UnitBytes + (lane >> 1) * 16 + (lane & 1) * 8 + (group & 7)
        }
        return blockBase + group * Self.blockVectors + lane
    }

    private mutating func writeCodeLane(slot: Int, codes: [UInt8]) {
        let block = slot / Self.blockVectors
        let lane = slot % Self.blockVectors
        if bitWidth == 4 {
            for g in 0 ..< groupCount {
                let byte = (codes[g * 2] & 0x0F) | ((codes[g * 2 + 1] & 0x0F) << 4)
                blockedCodes[codeOffset(block: block, group: g, lane: lane)] = byte
            }
        } else {
            for g in 0 ..< groupCount {
                let base = g * 4
                let byte =
                    (codes[base] & 0x03)
                    | ((codes[base + 1] & 0x03) << 2)
                    | ((codes[base + 2] & 0x03) << 4)
                    | ((codes[base + 3] & 0x03) << 6)
                blockedCodes[codeOffset(block: block, group: g, lane: lane)] = byte
            }
        }
    }

    private mutating func moveCodeLane(from src: Int, to dst: Int) {
        let sb = src / Self.blockVectors
        let sl = src % Self.blockVectors
        let db = dst / Self.blockVectors
        let dl = dst % Self.blockVectors
        for g in 0 ..< groupCount {
            blockedCodes[codeOffset(block: db, group: g, lane: dl)] =
                blockedCodes[codeOffset(block: sb, group: g, lane: sl)]
        }
    }

    private mutating func zeroCodeLane(at slot: Int) {
        let b = slot / Self.blockVectors
        let l = slot % Self.blockVectors
        for g in 0 ..< groupCount {
            blockedCodes[codeOffset(block: b, group: g, lane: l)] = 0
        }
    }
}
