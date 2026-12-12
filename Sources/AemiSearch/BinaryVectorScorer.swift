internal import AemiKernel
internal import AemiKernels

/// Quantization, Hamming distance, int8 rescoring, and bounded top-K heap selection
/// for offline binary/int8 semantic embeddings (`model2vec` / `document_vectors` / `document_chunks`).
///
/// Uses a fixed-size binary max-heap keyed by `(distance, index)` so scanning hundreds of
/// thousands of packed 512-bit codes allocates O(K) scratch memory with O(N log K) time.
public enum BinaryVectorScorer: Sendable {
    /// Single top-K match returned by ``shortlist(query:packedCodes:codeByteWidth:topK:)``.
    public struct ShortlistEntry: Hashable, Sendable {
        public let index: Int
        public let distance: Int

        public init(index: Int, distance: Int) {
            self.index = index
            self.distance = distance
        }
    }

    /// Sign-quantizes an `fp32` embedding into a packed bit-vector (MSB-first per byte).
    public static func quantizeBinary(_ vector: [Float]) -> [UInt8] {
        let byteWidth = (vector.count + 7) / 8
        var out = [UInt8](repeating: 0, count: byteWidth)
        for (idx, value) in vector.enumerated() where value > 0 {
            out[idx >> 3] |= UInt8(1 << (7 - (idx & 7)))
        }
        return out
    }

    /// Computes Hamming bit distance between two equally-sized packed binary codes
    /// via `AemiKernel.Popcount.hammingDistance` (NEON `vcnt` / x86-64 `POPCNT`).
    public static func hammingDistance(_ lhs: [UInt8], _ rhs: [UInt8]) -> Int {
        let count = min(lhs.count, rhs.count)
        guard count > 0 else { return 0 }
        return lhs.withUnsafeBufferPointer { lp in
            rhs.withUnsafeBufferPointer { rp in
                guard let lb = lp.baseAddress, let rb = rp.baseAddress else { return 0 }
                return unsafe AemiKernels.hammingDistance(lb, rb, count: count)
            }
        }
    }

    /// Normalized binary cosine-like similarity in `[0, 1]` from Hamming distance.
    public static func binarySimilarity(_ lhs: [UInt8], _ rhs: [UInt8]) -> Double {
        let bits = min(lhs.count, rhs.count) * 8
        guard bits > 0 else { return 0 }
        return 1.0 - Double(hammingDistance(lhs, rhs)) / Double(bits)
    }

    /// Rescores a full-precision `query` vector against an `int8 + f32-scale` payload (`dims + 4` bytes).
    ///
    /// Layout matches `apple-docs` `document_chunks.vec_i8`: first `dims` signed int8 values followed
    /// by a little-endian IEEE-754 float32 scale factor.
    public static func dotInt8(query: [Float], quantizedPayload: [UInt8]) -> Float {
        let dims = query.count
        guard quantizedPayload.count == dims + 4 else { return 0 }
        // SIMD mixed int8 * f32 dot product via `AemiKernel.VectorMath.dotInt8` (NEON / AVX2+FMA).
        let sum = quantizedPayload.withUnsafeBytes { raw in
            unsafe VectorMath.dotInt8(
                query: query,
                quantized: UnsafeRawBufferPointer(start: raw.baseAddress, count: dims)
            )
        }
        let scaleBits =
            UInt32(quantizedPayload[dims])
            | (UInt32(quantizedPayload[dims + 1]) << 8)
            | (UInt32(quantizedPayload[dims + 2]) << 16)
            | (UInt32(quantizedPayload[dims + 3]) << 24)
        return sum * Float(bitPattern: scaleBits)
    }

    /// Quantizes an `fp32` vector into signed `int8` bytes + scale (`max(|v|) / 127`) for `ARMv8.2 SDOT`
    /// (`VectorMath.dotInt8Int8`) scoring.
    public static func quantizeInt8(_ vector: [Float]) -> (codes: [Int8], scale: Float) {
        guard !vector.isEmpty else { return ([], 0) }
        var maxAbs: Float = 0
        for v in vector {
            let a = abs(v)
            if a > maxAbs { maxAbs = a }
        }
        guard maxAbs > 1e-12 else { return ([Int8](repeating: 0, count: vector.count), 0) }
        let scale = maxAbs / 127.0
        let inv = 127.0 / maxAbs
        var out = [Int8](repeating: 0, count: vector.count)
        for i in 0 ..< vector.count {
            let q = Int((vector[i] * inv).rounded())
            out[i] = Int8(max(-127, min(127, q)))
        }
        return (out, scale)
    }

    /// Quantized `int8 x int8` dot product powered by ARMv8.2 `SDOT` (`vdotq_s32`) / AVX2 via `VectorMath.dotInt8Int8`.
    public static func dotInt8SDOT(
        query: [Int8],
        queryScale: Float,
        corpus: [Int8],
        corpusScale: Float
    ) -> Float {
        guard !query.isEmpty, query.count == corpus.count else { return 0 }
        return Float(VectorMath.dotInt8Int8(query, corpus)) * (queryScale * corpusScale)
    }

    /// Selects the `topK` closest packed binary codes in a single linear pass using a bounded max-heap.
    public static func shortlist(
        query: [UInt8],
        packedCodes: [UInt8],
        codeByteWidth: Int,
        topK: Int
    ) -> [ShortlistEntry] {
        guard codeByteWidth > 0, topK > 0, query.count == codeByteWidth else { return [] }
        let codeCount = packedCodes.count / codeByteWidth
        guard codeCount > 0 else { return [] }

        let cap = min(topK, codeCount)
        // Single SIMD Hamming batch scan (`aemi_hamming_scan`: NEON `vcnt`+`vpadalq_u8` / x86-64 `POPCNT`)
        // followed by O(N log K) `AemiKernel.BoundedTopK` selection (exact `(distance, index)` tie-break).
        var distances = [UInt32](repeating: 0, count: codeCount)
        query.withUnsafeBufferPointer { qBuf in
            packedCodes.withUnsafeBufferPointer { cBuf in
                distances.withUnsafeMutableBufferPointer { dBuf in
                    guard let qBase = qBuf.baseAddress, let cBase = cBuf.baseAddress, let dBase = dBuf.baseAddress
                    else { return }
                    unsafe AemiKernels.hammingScan(
                        query: qBase,
                        corpus: cBase,
                        width: codeByteWidth,
                        count: codeCount,
                        into: dBase
                    )
                }
            }
        }
        var heap = BoundedTopK(capacity: cap)
        for idx in 0 ..< codeCount {
            heap.offer(dist: Int(distances[idx]), idx: idx)
        }
        return heap.sortedAscending().map { ShortlistEntry(index: $0.idx, distance: $0.dist) }
    }
}
