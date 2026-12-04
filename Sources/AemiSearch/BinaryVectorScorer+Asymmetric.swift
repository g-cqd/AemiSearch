internal import AemiKernel
internal import AemiKernels

/// Zero-reindex asymmetric 4-bit query × 1-bit document binary quantization shortlist (Elasticsearch BBQ /
/// RaBitQ SIGMOD 2024 bit-plane decomposition) backed by `AemiKernels.rabitqScan4` (NEON / AVX2 / SSE4.2).
///
/// Works directly over any LSB-first 1-bit sign-quantized corpus (`vec_bin`) without rotating or re-indexing:
/// affine-quantizes the float query into 4 bit-planes (`[0..15]`) and scores rows in L1-resident tiles
/// (`4,096` rows) via `lo * docPopcounts[r] + step * sum_{p=0..3} (1<<p) * popcount(qPlane[p] & doc[r])`,
/// retaining the exact top-K hits in an O(K) `TopKHeap`.
extension BinaryVectorScorer {
    /// One scored hit returned by ``shortlistAsymmetric4Bit(query:packedCodes:docPopcounts:dimensions:topK:)``.
    public struct AsymmetricHit: Hashable, Sendable {
        public let index: Int
        public let score: Float

        public init(index: Int, score: Float) {
            self.index = index
            self.score = score
        }
    }

    /// Quantized 4-bit query representation for asymmetric 4×1-bit scanning.
    public struct QuantizedQuery4Bit: Sendable {
        public let planes: [UInt8]
        public let lo: Float
        public let step: Float
        public let querySum: Double
    }

    /// Computes per-row bit popcounts for `packedCodes` (`count * codeByteWidth` bytes) via `VectorMath.rowPopcount`.
    public static func rowPopcounts(packedCodes: [UInt8], codeByteWidth: Int) -> [UInt16] {
        VectorMath.rowPopcount(corpus: packedCodes, width: codeByteWidth)
    }

    /// Affine-quantizes `query[0..<dims]` into 4 LSB-first bit-planes (`4 * byteWidth` bytes).
    public static func quantizeQuery4Bit(_ query: [Float], dimensions: Int? = nil) -> QuantizedQuery4Bit {
        let dims = dimensions ?? query.count
        let byteWidth = (dims + 7) / 8
        guard dims > 0, query.count >= dims else {
            return QuantizedQuery4Bit(planes: [], lo: 0, step: 1, querySum: 0)
        }
        var lo = query[0]
        var hi = query[0]
        for i in 1 ..< dims {
            let v = query[i]
            if v < lo { lo = v }
            if v > hi { hi = v }
        }
        let range = hi - lo
        let step: Float = range > 0 ? (range / 15.0) : 1.0
        let invStep: Float = range > 0 ? (15.0 / range) : 0.0
        var planes = [UInt8](repeating: 0, count: byteWidth * 4)
        var qSum = 0.0
        for d in 0 ..< dims {
            let q = max(0, min(15, Int(((query[d] - lo) * invStep).rounded())))
            qSum += Double(lo) + Double(q) * Double(step)
            let byteIdx = d >> 3
            let mask = UInt8(1 << (d & 7))
            if (q & 1) != 0 { planes[byteIdx] |= mask }
            if (q & 2) != 0 { planes[byteWidth + byteIdx] |= mask }
            if (q & 4) != 0 { planes[byteWidth * 2 + byteIdx] |= mask }
            if (q & 8) != 0 { planes[byteWidth * 3 + byteIdx] |= mask }
        }
        return QuantizedQuery4Bit(planes: planes, lo: lo, step: step, querySum: qSum)
    }

    /// Tiled single-pass asymmetric 4-bit query × 1-bit document shortlist over LSB-first packed codes.
    ///
    /// Processes `4,096` rows per L1-resident tile (`16 KiB` scratch) using `AemiKernels.rabitqScan4`
    /// and returns up to `topK` hits sorted descending by score (ties broken by ascending `index`).
    public static func shortlistAsymmetric4Bit(
        query: [Float],
        packedCodes: [UInt8],
        docPopcounts: [UInt16],
        dimensions: Int,
        topK: Int
    ) -> [AsymmetricHit] {
        let byteWidth = (dimensions + 7) / 8
        guard dimensions > 0, byteWidth > 0, topK > 0, query.count >= dimensions else { return [] }
        let rowCount = min(packedCodes.count / byteWidth, docPopcounts.count)
        guard rowCount > 0 else { return [] }

        let quantized = quantizeQuery4Bit(query, dimensions: dimensions)
        let tileRows = min(4_096, rowCount)
        var tile = [UInt32](repeating: 0, count: tileRows)
        var heap = TopKHeap<AsymmetricHit>(capacity: min(topK, rowCount)) { a, b in
            a.score != b.score ? a.score > b.score : a.index < b.index
        }
        let lo = quantized.lo
        let step = quantized.step

        quantized.planes.withUnsafeBufferPointer { qBuf in
            packedCodes.withUnsafeBufferPointer { cBuf in
                tile.withUnsafeMutableBufferPointer { tBuf in
                    guard let qBase = qBuf.baseAddress, let cBase = cBuf.baseAddress, let tBase = tBuf.baseAddress
                    else { return }
                    var cursor = 0
                    while cursor < rowCount {
                        let count = min(tileRows, rowCount - cursor)
                        unsafe AemiKernels.rabitqScan4(
                            queryPlanes: qBase,
                            corpus: cBase + cursor * byteWidth,
                            width: byteWidth,
                            count: count,
                            into: tBase
                        )
                        for offset in 0 ..< count {
                            let idx = cursor + offset
                            let score = lo * Float(docPopcounts[idx]) + step * Float(unsafe tBase[offset])
                            heap.insert(AsymmetricHit(index: idx, score: score))
                        }
                        cursor += count
                    }
                }
            }
        }
        return heap.sortedElements()
    }
}
