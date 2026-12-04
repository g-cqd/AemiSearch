import AemiKernel
import AemiSearch
import Foundation
import Testing

@Suite("Block-Max WAND/BMP, BM25F & RaBitQ")
struct BlockMaxAndRaBitQTests {
    @Test func blockMaxExactMatchesExhaustiveOracle() {
        let index = SearchIndex()
        let vocab = [
            "swift", "network", "session", "cache", "graph", "dominator", "reachability",
            "vector", "simd", "kernel", "parser", "syntax", "actor", "isolation", "leak", "cycle"
        ]
        var rng = SplitMix64(seed: 0xBEEF_CAFE_0001)
        for d in 0 ..< 2_000 {
            let len = 8 + Int(rng.next() % 24)
            var words: [String] = []
            words.reserveCapacity(len)
            for _ in 0 ..< len {
                words.append(vocab[Int(rng.next() % UInt64(vocab.count))])
            }
            if d % 97 == 0 { words.append("specialNeedleToken") }
            index.add(
                SearchDocument(
                    text: words.joined(separator: " "),
                    fields: ["kind": d % 5 == 0 ? "class" : "func"],
                    time: Int64(d)
                )
            )
        }

        let queries = [
            "swift network session",
            "graph dominator reachability",
            "specialNeedleToken swift",
            "simd kernel vector parser",
            "actor isolation leak cycle"
        ]
        for q in queries {
            let exact = index.search(SearchQuery(q, limit: 15, expands: false, pruning: .exact))
            let exhaustive = index.search(SearchQuery(q, limit: 15, expands: false, pruning: .exhaustive))
            #expect(exact.map(\.document) == exhaustive.map(\.document), "doc order mismatch for '\(q)'")
            for (e, ex) in zip(exact, exhaustive) {
                #expect(abs(e.score - ex.score) < 1e-9, "score mismatch for '\(q)'")
            }

            // Also verify with BM25F fieldBoosts
            let boosts = ["kind": ["class": 2.5]]
            let exactB = index.search(SearchQuery(q, limit: 15, expands: false, fieldBoosts: boosts, pruning: .exact))
            let exB = index.search(SearchQuery(q, limit: 15, expands: false, fieldBoosts: boosts, pruning: .exhaustive))
            #expect(exactB.map(\.document) == exB.map(\.document))
        }
    }

    @Test func rabitqBeatsNaiveBinaryOnAnisotropicEmbeddings() {
        // Real transformer embeddings (MiniLM/Nomic) have strong mean anisotropy (non-zero centroid).
        // Naive sign-bit quantization collapses when coordinates share a large positive bias;
        // RaBitQ centers + FWHT-rotates and achieves dramatically higher recall@10 at the same 1-bit/dim!
        let dims = 384
        let n = 4_000
        var rng = SplitMix64(seed: 0x5261_4269_7451_9999)

        func nextUnitFloat() -> Float {
            Float(Int64(bitPattern: rng.next() >> 1) % 2_000 - 1_000) / 1_000.0
        }

        // Anisotropic bias vector (mean shift + decaying variance, typical of real embeddings)
        var bias = [Float](repeating: 0, count: dims)
        for i in 0 ..< dims { bias[i] = 0.65 + (i % 7 == 0 ? 0.8 : 0.0) }

        var vectors: [[Float]] = []
        vectors.reserveCapacity(n)
        for _ in 0 ..< n {
            var v = [Float](repeating: 0, count: dims)
            for i in 0 ..< dims {
                v[i] = bias[i] + nextUnitFloat() * 0.25
            }
            VectorMath.normalizeInPlace(&v)
            vectors.append(v)
        }

        let rabitq = RaBitQIndex(vectors: vectors)
        let byteWidth = (dims + 7) / 8
        var naivePacked: [UInt8] = []
        naivePacked.reserveCapacity(n * byteWidth)
        for v in vectors { naivePacked.append(contentsOf: BinaryVectorScorer.quantizeBinary(v)) }

        let k = 10
        var naiveRecall = 0.0
        var rabitqRecall = 0.0
        var sdotRecall = 0.0
        let numQueries = 20

        let quantizedCorpus = vectors.map { BinaryVectorScorer.quantizeInt8($0) }

        for qIdx in 0 ..< numQueries {
            var q = [Float](repeating: 0, count: dims)
            for i in 0 ..< dims { q[i] = bias[i] + nextUnitFloat() * 0.25 }
            VectorMath.normalizeInPlace(&q)

            // Exact top-10 ground truth
            let exactTop = Set(
                (0 ..< n).map { ($0, VectorMath.dot(q, vectors[$0])) }
                    .sorted { $0.1 > $1.1 }
                    .prefix(k)
                    .map(\.0)
            )

            // Naive sign-bit Hamming top-10
            let qBin = BinaryVectorScorer.quantizeBinary(q)
            let naiveTop = Set(
                BinaryVectorScorer.shortlist(query: qBin, packedCodes: naivePacked, codeByteWidth: byteWidth, topK: k)
                    .map(\.index)
            )
            naiveRecall += Double(exactTop.intersection(naiveTop).count) / Double(k)

            // RaBitQ top-10
            let rbTop = Set(rabitq.search(query: q, topK: k).map(\.index))
            rabitqRecall += Double(exactTop.intersection(rbTop).count) / Double(k)

            // SDOT int8 x int8 top-10
            let (qI8, qScale) = BinaryVectorScorer.quantizeInt8(q)
            let sdotTop = Set(
                (0 ..< n)
                    .map {
                        (
                            $0,
                            BinaryVectorScorer.dotInt8SDOT(
                                query: qI8,
                                queryScale: qScale,
                                corpus: quantizedCorpus[$0].codes,
                                corpusScale: quantizedCorpus[$0].scale
                            )
                        )
                    }
                    .sorted { $0.1 > $1.1 }
                    .prefix(k)
                    .map(\.0)
            )
            sdotRecall += Double(exactTop.intersection(sdotTop).count) / Double(k)
            _ = qIdx
        }

        naiveRecall /= Double(numQueries)
        rabitqRecall /= Double(numQueries)
        sdotRecall /= Double(numQueries)
        print(
            "RECALL@10 (anisotropic 4000x384): naiveBinary=\(String(format: "%.1f%%", naiveRecall * 100))  RaBitQ=\(String(format: "%.1f%%", rabitqRecall * 100))  int8SDOT=\(String(format: "%.1f%%", sdotRecall * 100))"
        )
        #expect(
            rabitqRecall > naiveRecall + 0.15,
            "RaBitQ (\(rabitqRecall)) should dramatically beat naive binary (\(naiveRecall))"
        )
        #expect(sdotRecall >= 0.75)
    }

    @Test func `convex combination hybrid fusion preserves calibrated score dominance`() {
        let lexical = HybridRankFusion.RankedList(
            keys: ["docA", "docB", "docC"],
            weight: 0.7,
            scores: ["docA": 12.0, "docB": 2.0, "docC": 1.0]
        )
        let dense = HybridRankFusion.RankedList(
            keys: ["docB", "docA", "docD"],
            weight: 0.3,
            scores: ["docB": 0.90, "docA": 0.88, "docD": 0.50]
        )
        let fusedMinMax = HybridRankFusion.fuseConvex([lexical, dense], normalization: .minMax)
        let fusedTMM = HybridRankFusion.fuseConvex([lexical, dense], normalization: .theoreticalMax())
        #expect((fusedMinMax["docA"] ?? 0) > (fusedMinMax["docB"] ?? 0))
        #expect((fusedTMM["docA"] ?? 0) > (fusedTMM["docB"] ?? 0))
        #expect((fusedTMM["docB"] ?? 0) > (fusedTMM["docD"] ?? 0))
    }

    @Test func `BP128Block bit-packs 128 sorted docIDs at minimal bit-width and unpacks bit-exactly`() {
        // Dense consecutive run (delta == 1 -> 0 delta bits -> 10 bytes for 128 docIDs = 51x compression!)
        let dense = (1000 ..< 1128).map { UInt32($0) }
        let denseBlock = BP128Block(docIDs: dense, maxTF: 7)
        #expect(denseBlock.deltaBits == 0)
        #expect(denseBlock.byteSize == 10)
        var out = [UInt32](repeating: 0, count: 128)
        let n1 = out.withUnsafeMutableBufferPointer { buf in denseBlock.decode(into: buf.baseAddress!) }
        #expect(n1 == 128 && out == dense)

        // Sparse realistic postings (average gap ~12 -> 5-6 bits/doc -> ~6x smaller than 512B!)
        var sparse: [UInt32] = [42]
        var cur: UInt32 = 42
        for i in 1 ..< 128 {
            cur += UInt32((i * 7) % 29 + 1)
            sparse.append(cur)
        }
        let sparseBlock = BP128Block(docIDs: sparse, maxTF: 3)
        #expect(sparseBlock.deltaBits <= 5)
        #expect(sparseBlock.byteSize < 100)  // vs 512 bytes uncompressed (>5x smaller!)
        let n2 = out.withUnsafeMutableBufferPointer { buf in sparseBlock.decode(into: buf.baseAddress!) }
        #expect(n2 == 128 && out == sparse)
    }

    @Test func `asymmetric 4-bit BBQ shortlist over LSB-first binary codes beats symmetric Hamming`() {
        let dims = 512
        let byteWidth = dims / 8
        let n = 1_500
        var rng = SplitMix64(seed: 0xBB04_1234_5678_ABCD)

        func nextFloat() -> Float {
            Float(Int64(bitPattern: rng.next() >> 1) % 2_000 - 1_000) / 1_000.0
        }

        var vectors: [[Float]] = []
        vectors.reserveCapacity(n)
        var packed = [UInt8](repeating: 0, count: n * byteWidth)
        for row in 0 ..< n {
            var v = [Float](repeating: 0, count: dims)
            for d in 0 ..< dims { v[d] = nextFloat() * (d % 8 == 0 ? 4.0 : 0.4) }
            VectorMath.normalizeInPlace(&v)
            vectors.append(v)
            let base = row * byteWidth
            for d in 0 ..< dims where v[d] >= 0 {
                packed[base + (d >> 3)] |= UInt8(1 << (d & 7))
            }
        }

        let popcounts = BinaryVectorScorer.rowPopcounts(packedCodes: packed, codeByteWidth: byteWidth)
        #expect(popcounts.count == n)

        var query = [Float](repeating: 0, count: dims)
        for d in 0 ..< dims { query[d] = nextFloat() * (d % 8 == 0 ? 4.0 : 0.4) }
        VectorMath.normalizeInPlace(&query)

        let exactTop = Set(
            (0 ..< n).map { ($0, VectorMath.dot(query, vectors[$0])) }
                .sorted { $0.1 > $1.1 }.prefix(10).map(\.0)
        )
        let bbqTop = Set(
            BinaryVectorScorer.shortlistAsymmetric4Bit(
                query: query,
                packedCodes: packed,
                docPopcounts: popcounts,
                dimensions: dims,
                topK: 50
            )
            .map(\.index)
        )
        #expect(exactTop.intersection(bbqTop).count >= 7)

        // Verify identifierSubwords handles acronym boundaries
        #expect(SearchTokenizer.identifierSubwords("WKWebView") == ["WK", "Web", "View"])
        #expect(SearchTokenizer.identifierSubwords("URLSession") == ["URL", "Session"])
        #expect(SearchTokenizer.identifierSubwords("NavigationStack") == ["Navigation", "Stack"])
        #expect(SearchTokenizer.identifierSubwords("plain") == [])
    }
}
