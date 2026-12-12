internal import AemiKernel
internal import AemiKernels

/// RaBitQ 1-bit randomized orthogonal quantization with 4-bit query bit-plane SIMD scoring
/// (Gao & Long, *RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for
/// Approximate Nearest Neighbor Search*, SIGMOD 2024 / Extended RaBitQ, SIGMOD 2025).
///
/// Why RaBitQ beats naive sign-bit binary quantization (`BinaryVectorScorer.quantizeBinary`):
/// 1. Applies a fast, deterministic orthogonal rotation `P = H * D` (random diagonal sign flips `D` followed
///    by an $O(d \log d)$ SIMD Fast Walsh–Hadamard Transform `VectorMath.orthogonalFWHTInPlace`) around the
///    corpus centroid `c`, eliminating embedding anisotropy.
/// 2. Quantizes each rotated unit residual `x̄ = P(x - c) / ||x - c||` to 1 bit (`b[i] = x̄[i] >= 0 ? 1 : 0`)
///    and stores just 2 floats per vector (`norm`, `xDotO = ⟨x̄, ō⟩`).
/// 3. At query time, rotates the query `q̄ = P(q - c) / ||q - c||`, quantizes `q̄` to 4-bit integers laid out
///    as 4 bit-planes, and evaluates **exact unbiased inner-product estimates** across the entire corpus in one
///    SIMD `AemiKernels.rabitqScan4` (`vandq_u8` + `vcntq_u8` + `vpadalq_u8`) batch pass.
public struct RaBitQIndex: Sendable {
    /// Quantization strategy selectable by callers comparing recall vs speed vs memory.
    public enum Strategy: Sendable, Equatable {
        /// Classic sign-bit Hamming shortlist (zero training/centroid, 1 bit/dim).
        case naiveBinary
        /// RaBitQ FWHT orthogonal rotation + unbiased 4-bit query bit-plane estimator (1 bit/dim + 8 B/vec).
        case rabitq
        /// Full-precision / SDOT `int8 x int8` quantized scoring (1 byte/dim + 4 B/vec).
        case int8SDOT
    }

    public struct ScoredHit: Hashable, Sendable {
        public let index: Int
        public let score: Float

        public init(index: Int, score: Float) {
            self.index = index
            self.score = score
        }
    }

    /// Original vector dimensionality.
    public let dimensions: Int
    /// Power-of-2 padded dimension used by FWHT (`paddedDims >= dimensions`).
    public let paddedDims: Int
    /// Bytes per packed 1-bit code (`paddedDims / 8`).
    public let byteWidth: Int
    /// Number of indexed vectors.
    public let count: Int
    /// Corpus centroid in original space (length `paddedDims`, zero-padded).
    private let centroid: [Float]
    /// Deterministic Rademacher diagonal signs (+1 / -1) for `P = H * D`.
    private let signs: [Float]
    /// Packed 1-bit corpus codes (`count * byteWidth` bytes, LSB-first per byte for `aemi_rabitq_scan4`).
    private let packedCodes: [UInt8]
    /// Per-vector residual norm `||x - c||_2`.
    private let residualNorms: [Float]
    /// Per-vector alignment `⟨x̄, ō⟩` (always positive, bounded below by ~0.7979 in high dimensions).
    private let alignment: [Float]
    /// Per-vector popcount of 1-bits in `o` (needed to convert `{0,1}` bit-dot to `{-1,+1}` inner product).
    private let codePopcounts: [Float]
    /// Precomputed `⟨x, c⟩` for exact cosine/dot reconstruction when vectors are unit-normalized.
    private let dotCentroid: [Float]

    /// Builds a RaBitQ index from row-major `vectors` (`count` vectors of `dimensions` floats).
    public init(vectors: [[Float]], seed: UInt64 = 0x5261_4269_7451_0001) {
        let count = vectors.count
        let dims = vectors.first?.count ?? 0
        self.count = count
        self.dimensions = dims
        var p = 2
        while p < dims { p <<= 1 }
        self.paddedDims = dims > 0 ? p : 0
        self.byteWidth = self.paddedDims / 8

        guard count > 0, dims > 0 else {
            self.centroid = []
            self.signs = []
            self.packedCodes = []
            self.residualNorms = []
            self.alignment = []
            self.codePopcounts = []
            self.dotCentroid = []
            return
        }

        // 1. Compute corpus centroid (padded to power-of-2).
        var c = [Float](repeating: 0, count: p)
        let invN = 1.0 / Float(count)
        for v in vectors {
            for i in 0 ..< dims { c[i] += v[i] }
        }
        for i in 0 ..< dims { c[i] *= invN }
        self.centroid = c

        // 2. Deterministic Rademacher diagonal signs via SplitMix64.
        var rng = SplitMix64(seed: seed)
        var s = [Float](repeating: 1, count: p)
        for i in 0 ..< p { s[i] = (rng.next() & 1) == 0 ? 1.0 : -1.0 }
        self.signs = s

        // 3. Rotate and 1-bit quantize every residual vector.
        let bw = p / 8
        let invSqrtD = 1.0 / Float(p).squareRoot()
        var codes = [UInt8](repeating: 0, count: count * bw)
        var norms = [Float](repeating: 0, count: count)
        var aligns = [Float](repeating: 1, count: count)
        var pops = [Float](repeating: 0, count: count)
        var dotsC = [Float](repeating: 0, count: count)

        var scratch = [Float](repeating: 0, count: p)
        for idx in 0 ..< count {
            let v = vectors[idx]
            var dc: Float = 0
            for i in 0 ..< dims {
                dc += v[i] * c[i]
                scratch[i] = (v[i] - c[i]) * s[i]
            }
            for i in dims ..< p { scratch[i] = 0 }
            dotsC[idx] = dc

            let normSq = VectorMath.l2NormSquared(scratch)
            let norm = normSq.squareRoot()
            norms[idx] = norm
            guard norm > 1e-12 else { continue }

            // Orthogonal FWHT rotation: preserves L2 norm exactly!
            VectorMath.orthogonalFWHTInPlace(&scratch)

            let invNorm = 1.0 / norm
            let base = idx * bw
            var dotO: Float = 0
            var ones = 0
            for i in 0 ..< p {
                let unitVal = scratch[i] * invNorm
                if unitVal >= 0 {
                    codes[base + (i >> 3)] |= UInt8(1 << (i & 7))
                    dotO += unitVal * invSqrtD
                    ones += 1
                } else {
                    dotO -= unitVal * invSqrtD
                }
            }
            aligns[idx] = max(dotO, 1e-6)
            pops[idx] = Float(ones)
        }

        self.packedCodes = codes
        self.residualNorms = norms
        self.alignment = aligns
        self.codePopcounts = pops
        self.dotCentroid = dotsC
    }

    /// Searches for the `topK` highest estimated inner-product vectors for `query` using the 4-bit bit-plane
    /// SIMD popcount estimator (`AemiKernels.rabitqScan4`).
    public func search(query: [Float], topK: Int) -> [ScoredHit] {
        guard count > 0, topK > 0, query.count == dimensions else { return [] }
        let prepared = prepareQuery(query)
        guard prepared.qNorm > 1e-12 else {
            return (0 ..< min(topK, count)).map { ScoredHit(index: $0, score: dotCentroid[$0]) }
        }

        let rawDots = VectorMath.rabitqScan4(
            queryPlanes: prepared.planes,
            corpus: packedCodes,
            width: byteWidth,
            count: count
        )
        let invSqrtD = 1.0 / Float(paddedDims).squareRoot()
        let baseShift = prepared.qDotC - prepared.cNormSq
        let qBarLinearSum = Float(paddedDims) * prepared.qMin + prepared.delta * prepared.qBarSum

        var shortlist = TopKHeap<ScoredHit>(capacity: min(topK, count)) { a, b in
            a.score != b.score ? a.score > b.score : a.index < b.index
        }
        for v in 0 ..< count {
            let dotOne = prepared.qMin * codePopcounts[v] + prepared.delta * Float(rawDots[v])
            let oDotQ = (2.0 * dotOne - qBarLinearSum) * invSqrtD
            let residualEst = residualNorms[v] * prepared.qNorm * oDotQ / alignment[v]
            shortlist.insert(ScoredHit(index: v, score: residualEst + dotCentroid[v] + baseShift))
        }
        return shortlist.sortedElements()
    }

    private struct PreparedQuery {
        let qNorm: Float
        let qDotC: Float
        let cNormSq: Float
        let qMin: Float
        let delta: Float
        let qBarSum: Float
        let planes: [UInt8]
    }

    private func prepareQuery(_ query: [Float]) -> PreparedQuery {
        let p = paddedDims
        let bw = byteWidth
        var qRot = [Float](repeating: 0, count: p)
        var qDotC: Float = 0
        var cNormSq: Float = 0
        for i in 0 ..< dimensions {
            qDotC += query[i] * centroid[i]
            cNormSq += centroid[i] * centroid[i]
            qRot[i] = (query[i] - centroid[i]) * signs[i]
        }
        let qNorm = VectorMath.l2NormSquared(qRot).squareRoot()
        guard qNorm > 1e-12 else {
            return PreparedQuery(qNorm: 0, qDotC: qDotC, cNormSq: cNormSq, qMin: 0, delta: 1, qBarSum: 0, planes: [])
        }
        VectorMath.orthogonalFWHTInPlace(&qRot)
        let invQNorm = 1.0 / qNorm
        var qMin = Float.greatestFiniteMagnitude
        var qMax = -Float.greatestFiniteMagnitude
        for i in 0 ..< p {
            qRot[i] *= invQNorm
            if qRot[i] < qMin { qMin = qRot[i] }
            if qRot[i] > qMax { qMax = qRot[i] }
        }
        let delta = max((qMax - qMin) / 15.0, 1e-12)
        let invDelta = 1.0 / delta
        var planes = [UInt8](repeating: 0, count: 4 * bw)
        var qBarSum: Float = 0
        for i in 0 ..< p {
            let qInt = max(0, min(15, Int(((qRot[i] - qMin) * invDelta + 0.5).rounded(.down))))
            qBarSum += Float(qInt)
            let byteIdx = i >> 3
            let bitMask = UInt8(1 << (i & 7))
            for bit in 0 ..< 4 where (qInt & (1 << bit)) != 0 {
                planes[bit * bw + byteIdx] |= bitMask
            }
        }
        return PreparedQuery(
            qNorm: qNorm,
            qDotC: qDotC,
            cNormSq: cNormSq,
            qMin: qMin,
            delta: delta,
            qBarSum: qBarSum,
            planes: planes
        )
    }
}
