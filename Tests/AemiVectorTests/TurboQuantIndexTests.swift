import AemiKernel
import AemiVector
import Testing

#if canImport(Darwin)
    import Darwin
#elseif canImport(Glibc)
    import Glibc
#endif

@Suite("TurboQuantIndex end-to-end")
struct TurboQuantIndexTests {
    private static func makeAnisotropic(count: Int, dim: Int, seed: UInt64) -> [[Float]] {
        var rng = SplitMix64(seed: seed)
        let bias = (0 ..< dim).map { Float(0.65) + ($0 % 7 == 0 ? Float(0.8) : 0) }
        return (0 ..< count)
            .map { _ in
                var v = (0 ..< dim)
                    .map { i in
                        let u = Float(Int64(bitPattern: rng.next() >> 1) % 2001 - 1000) / 1000.0
                        return bias[i] + u * 0.25
                    }
                VectorMath.normalizeInPlace(&v)
                return v
            }
    }

    @Test func `4-bit and 2-bit centered TurboQuantIndex deliver high recall on anisotropic 384d embeddings`() throws {
        let dim = 384
        let corpus = Self.makeAnisotropic(count: 1_000, dim: dim, seed: 0xAA11_0001)
        let queries = Self.makeAnisotropic(count: 30, dim: dim, seed: 0xAA11_0002)
        let idx4 = try TurboQuantIndex.build(vectors: corpus, bitWidth: 4, centered: true)
        let idx2 = try TurboQuantIndex.build(vectors: corpus, bitWidth: 2, centered: true)
        let idx4NoVM8 = try TurboQuantIndex.build(vectors: corpus, bitWidth: 4, centered: true, preferSMMLA: false)

        var r10_4 = 0.0
        var r10_4Staged = 0.0
        var r10_2 = 0.0
        let k = 10

        for q in queries {
            let gt = Set(
                corpus.enumerated()
                    .map { (UInt64($0.offset), VectorMath.dot(q, $0.element)) }
                    .sorted { $0.1 > $1.1 }
                    .prefix(k)
                    .map(\.0)
            )
            let h4 = try idx4.search(query: q, topK: k, mode: .full(rescoreFactor: 4))
            let h4NoVM8 = try idx4NoVM8.search(query: q, topK: k, mode: .full(rescoreFactor: 4))
            let h4Scalar = try idx4.search(query: q, topK: k, mode: .full(rescoreFactor: 4), backend: .scalar)
            let h4Staged = try idx4.search(query: q, topK: k, mode: .staged(shortlistFactor: 16))
            let h2 = try idx2.search(query: q, topK: k, mode: .full(rescoreFactor: 4))

            // SIMD SMMLA and scalar SMMLA must return identical hits and bit-identical rescored scores.
            #expect(h4 == h4Scalar)
            // vm8 SMMLA and sequential LUT must agree on top-k hits after rescoring.
            #expect(h4.map(\.id) == h4NoVM8.map(\.id))

            r10_4 += Double(Set(h4.map(\.id)).intersection(gt).count) / Double(k)
            r10_4Staged += Double(Set(h4Staged.map(\.id)).intersection(gt).count) / Double(k)
            r10_2 += Double(Set(h2.map(\.id)).intersection(gt).count) / Double(k)
        }

        r10_4 /= Double(queries.count)
        r10_4Staged /= Double(queries.count)
        r10_2 /= Double(queries.count)
        #expect(r10_4 > 0.85, "4-bit centered R@10 too low: \(r10_4)")
        #expect(r10_4Staged > 0.78, "4-bit staged R@10 too low: \(r10_4Staged)")
        #expect(r10_2 > 0.55, "2-bit centered R@10 too low: \(r10_2)")
    }

    @Test func `O(1) swapRemove, allowIDs filter, and bitmask block-skip preserve exact search semantics`() throws {
        let dim = 64
        let n = 100  // spans 4 blocks of 32
        let corpus = Self.makeAnisotropic(count: n, dim: dim, seed: 0xBB22_0001)
        let ids = (0 ..< n).map { UInt64(1_000 + $0 * 3) }
        var index = try TurboQuantIndex.build(vectors: corpus, ids: ids, bitWidth: 4, centered: true)
        #expect(index.count == n)
        #expect(throws: VectorQuantError.duplicateID(ids[0])) { _ = try index.add(corpus[0], id: ids[0]) }

        // Remove 40 vectors spanning block boundaries (including slot 0, 31, 32, 63, 64, last).
        for i in stride(from: 0, to: 80, by: 2) {
            let removed = index.remove(id: ids[i])
            #expect(removed)
            #expect(!index.contains(id: ids[i]))
        }
        let missingRemoved = index.remove(id: 999_999)
        #expect(!missingRemoved)
        #expect(index.count == n - 40)

        // Every surviving vector must still retrieve itself as top-1!
        for i in stride(from: 1, to: n, by: 2) {
            let hits = try index.search(query: corpus[i], topK: 3)
            #expect(hits.first?.id == ids[i], "surviving vector \(ids[i]) lost top-1 after swapRemove")
        }

        // Allowlist filtering: only IDs in `allowed` may appear, across both full and staged modes.
        let allowed: [UInt64] = [ids[1], ids[5], ids[85], ids[97]]
        let fFull = try index.search(query: corpus[85], topK: 10, mode: .full(), allowIDs: allowed)
        let fStaged = try index.search(query: corpus[85], topK: 10, mode: .staged(), allowIDs: allowed)
        #expect(Set(fFull.map(\.id)) == Set(allowed))
        #expect(Set(fStaged.map(\.id)) == Set(allowed))
        #expect(fFull.first?.id == ids[85])
        #expect(fStaged.first?.id == ids[85])
    }

    @Test func `binary snapshot round-trips across vm8 and sequential layouts and rejects corruption`() throws {
        let dim = 128
        let corpus = Self.makeAnisotropic(count: 75, dim: dim, seed: 0xCC33_0001)
        let ids = (0 ..< 75).map { UInt64(500 + $0) }
        let original = try TurboQuantIndex.build(vectors: corpus, ids: ids, bitWidth: 4, centered: true)

        let bytes = original.serialized()
        let restoredVM8 = try TurboQuantIndex(serialized: bytes, preferSMMLA: true)
        let restoredSeq = try TurboQuantIndex(serialized: bytes, preferSMMLA: false)
        #expect(restoredVM8.count == original.count)
        #expect(restoredSeq.count == original.count)

        let q = corpus[42]
        let hOrig = try original.search(query: q, topK: 8)
        let hVM8 = try restoredVM8.search(query: q, topK: 8)
        let hSeq = try restoredSeq.search(query: q, topK: 8)
        #expect(hVM8 == hOrig)
        #expect(hSeq == hOrig)

        // Single bit flip must fail CRC32C check.
        var corrupted = bytes
        corrupted[bytes.count / 2] ^= 0x01
        #expect(throws: VectorQuantError.corruptedSnapshot("CRC32C checksum mismatch")) {
            _ = try TurboQuantIndex(serialized: corrupted)
        }
        // Truncated snapshot rejected cleanly.
        #expect(throws: VectorQuantError.self) {
            _ = try TurboQuantIndex(serialized: Array(bytes.prefix(16)))
        }

        // Atomic write to temp file + read back.
        let path = "/tmp/aemi-tq-test-\(getpid())-\(UInt64.random(in: 0 ... UInt64.max)).atq"
        defer { _ = unlink(path) }
        try original.writeAtomically(toPath: path)
        let fd = open(path, O_RDONLY)
        #expect(fd >= 0)
        var readBack = [UInt8](repeating: 0, count: bytes.count)
        let nRead = readBack.withUnsafeMutableBytes { buf in read(fd, buf.baseAddress, buf.count) }
        _ = close(fd)
        #expect(nRead == bytes.count)
        #expect(readBack == bytes)
    }

    @Test func `searchBatch SMMLA matches single-query search bit-for-bit and includeSignPlane=false saves RAM`() throws
    {
        let dim = 128
        let corpus = Self.makeAnisotropic(count: 150, dim: dim, seed: 0xDD44_0001)
        let queries = Self.makeAnisotropic(count: 7, dim: dim, seed: 0xDD44_0002)
        let withSign = try TurboQuantIndex.build(vectors: corpus, bitWidth: 4, centered: true, includeSignPlane: true)
        let noSign = try TurboQuantIndex.build(vectors: corpus, bitWidth: 4, centered: true, includeSignPlane: false)

        // Omitting the 1-bit sign plane saves ~20% RAM on 4-bit indexes and survives snapshot roundtrip.
        #expect(noSign.memoryBytes < withSign.memoryBytes)
        let restored = try TurboQuantIndex(serialized: noSign.serialized())
        #expect(!restored.hasSignPlane)
        #expect(restored.memoryBytes == noSign.memoryBytes)

        // searchBatch (odd count = 3 pairs + 1 tail) matches single-query search bit-for-bit!
        let batch = try restored.searchBatch(queries: queries, topK: 8, mode: .full(rescoreFactor: 4))
        let batchScalar = try restored.searchBatch(
            queries: queries,
            topK: 8,
            mode: .full(rescoreFactor: 4),
            backend: .scalar
        )
        #expect(batch == batchScalar)
        for (i, q) in queries.enumerated() {
            let single = try withSign.search(query: q, topK: 8, mode: .full(rescoreFactor: 4))
            #expect(batch[i] == single)
        }
    }
}
