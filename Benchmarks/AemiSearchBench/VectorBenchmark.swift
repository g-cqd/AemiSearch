import AemiKernel
import AemiKernels
import AemiSearch
import AemiVector
import Foundation

enum VectorBenchmark {
    static func runAll() throws {
        print("AemiVector / AemiSearch Release Benchmark (hasI8MM=\(AemiKernels.hasI8MM))")
        try runWorkload(name: "Anisotropic 384d (AemiSearch)", count: 50_000, dim: 384, queries: 40, mode: .anisotropic)
        try runWorkload(
            name: "Matryoshka/MRL 768d (Clustered)",
            count: 50_000,
            dim: 768,
            queries: 40,
            mode: .matryoshka
        )
    }

    private enum Distribution { case anisotropic, matryoshka }

    private static func runWorkload(
        name: String,
        count: Int,
        dim: Int,
        queries nq: Int,
        mode: Distribution
    ) throws {
        var rng = SplitMix64(seed: 0xBE4C_0001 ^ UInt64(dim))
        let (corpus, queryVecs) = generate(count: count, queries: nq, dim: dim, mode: mode, rng: &rng)
        let k = 10

        // Exact ground truth + F32 SIMD dot baseline
        let clock = ContinuousClock()
        var gtSets: [Set<Int>] = []
        var gtTop1: [Int] = []
        gtSets.reserveCapacity(nq)
        gtTop1.reserveCapacity(nq)

        var f32Times: [Double] = []
        for q in queryVecs {
            var scores = [Float](repeating: 0, count: count)
            let dt = clock.measure {
                for i in 0 ..< count { scores[i] = VectorMath.dot(q, corpus[i]) }
            }
            f32Times.append(ms(dt))
            let ranked = scores.enumerated().sorted { $0.element > $1.element }
            gtTop1.append(ranked[0].offset)
            gtSets.append(Set(ranked.prefix(k).map(\.offset)))
        }

        // Build indexes
        let rabitq = RaBitQIndex(vectors: corpus)
        let tq4SMMLA = try TurboQuantIndex.build(vectors: corpus, bitWidth: 4, centered: true, preferSMMLA: true)
        let tq4LUT = try TurboQuantIndex.build(vectors: corpus, bitWidth: 4, centered: true, preferSMMLA: false)
        let tq2LUT = try TurboQuantIndex.build(vectors: corpus, bitWidth: 2, centered: true, preferSMMLA: false)
        let qInt8 = corpus.map { BinaryVectorScorer.quantizeInt8($0) }

        print("\n=== \(name) | N=\(count), D=\(dim), nq=\(nq), k=\(k) ===")
        print(
            "Method".padding(toLength: 36, withPad: " ", startingAt: 0)
                + "   MiB   p50 ms   p95 ms     R@1    R@10"
        )

        reportRow("F32 SIMD dot (exact oracle)", bytes: count * dim * 4, times: f32Times, r1: 1, r10: 1)

        // int8 SDOT
        var i8Times: [Double] = []
        var i8R1 = 0.0
        var i8R10 = 0.0
        for (qi, q) in queryVecs.enumerated() {
            var top: [(Int, Float)] = []
            let dt = clock.measure {
                let (qCodes, qScale) = BinaryVectorScorer.quantizeInt8(q)
                var scores = [Float](repeating: 0, count: count)
                for i in 0 ..< count {
                    scores[i] = BinaryVectorScorer.dotInt8SDOT(
                        query: qCodes,
                        queryScale: qScale,
                        corpus: qInt8[i].codes,
                        corpusScale: qInt8[i].scale
                    )
                }
                top = scores.enumerated().sorted { $0.element > $1.element }.prefix(k).map { ($0.offset, $0.element) }
            }
            i8Times.append(ms(dt))
            if top[0].0 == gtTop1[qi] { i8R1 += 1 }
            i8R10 += Double(Set(top.map(\.0)).intersection(gtSets[qi]).count) / Double(k)
        }
        reportRow(
            "AemiSearch int8 SDOT",
            bytes: count * (dim + 4),
            times: i8Times,
            r1: i8R1 / Double(nq),
            r10: i8R10 / Double(nq)
        )

        // RaBitQ 1-bit
        var rbTimes: [Double] = []
        var rbR1 = 0.0
        var rbR10 = 0.0
        for (qi, q) in queryVecs.enumerated() {
            var hits: [RaBitQIndex.ScoredHit] = []
            let dt = clock.measure { hits = rabitq.search(query: q, topK: k) }
            rbTimes.append(ms(dt))
            if hits.first?.index == gtTop1[qi] { rbR1 += 1 }
            rbR10 += Double(Set(hits.map(\.index)).intersection(gtSets[qi]).count) / Double(k)
        }
        reportRow(
            "AemiSearch RaBitQ 1-bit (padded)",
            bytes: count * (rabitq.byteWidth + 16),
            times: rbTimes,
            r1: rbR1 / Double(nq),
            r10: rbR10 / Double(nq)
        )

        // TurboQuant variants
        try benchTQ(
            "TQ 4-bit SMMLA (vm8, full+rescore)",
            idx: tq4SMMLA,
            mode: .full(rescoreFactor: 4),
            queries: queryVecs,
            gt1: gtTop1,
            gtK: gtSets,
            k: k
        )
        try benchTQ(
            "TQ 4-bit SMMLA (vm8, scan only)",
            idx: tq4SMMLA,
            mode: .full(rescoreFactor: 0),
            queries: queryVecs,
            gt1: gtTop1,
            gtK: gtSets,
            k: k
        )
        let tq4Compact = try TurboQuantIndex.build(
            vectors: corpus,
            bitWidth: 4,
            centered: true,
            preferSMMLA: true,
            includeSignPlane: false
        )
        var batchHits: [[VectorSearchHit]] = []
        let batchDt = clock.measure {
            batchHits = (try? tq4Compact.searchBatch(queries: queryVecs, topK: k, mode: .full(rescoreFactor: 4))) ?? []
        }
        let batchPerQ = ms(batchDt) / Double(nq)
        var bR1 = 0.0
        var bR10 = 0.0
        for (qi, hits) in batchHits.enumerated() {
            if hits.first.map({ Int($0.id) }) == gtTop1[qi] { bR1 += 1 }
            bR10 += Double(Set(hits.map { Int($0.id) }).intersection(gtSets[qi]).count) / Double(k)
        }
        reportRow(
            "TQ 4-bit SMMLA batch2 (no-sign)",
            bytes: tq4Compact.memoryBytes,
            times: [batchPerQ],
            r1: bR1 / Double(nq),
            r10: bR10 / Double(nq)
        )
        try benchTQ(
            "TQ 4-bit NEON LUT (seq, full)",
            idx: tq4LUT,
            mode: .full(rescoreFactor: 4),
            queries: queryVecs,
            gt1: gtTop1,
            gtK: gtSets,
            k: k
        )
        try benchTQ(
            "TQ 4-bit staged (sign1 -> f32)",
            idx: tq4SMMLA,
            mode: .staged(shortlistFactor: 16),
            queries: queryVecs,
            gt1: gtTop1,
            gtK: gtSets,
            k: k
        )
        try benchTQ(
            "TQ 2-bit NEON LUT (seq, full)",
            idx: tq2LUT,
            mode: .full(rescoreFactor: 4),
            queries: queryVecs,
            gt1: gtTop1,
            gtK: gtSets,
            k: k
        )
        try benchTQ(
            "TQ 2-bit staged (sign1 -> f32)",
            idx: tq2LUT,
            mode: .staged(shortlistFactor: 16),
            queries: queryVecs,
            gt1: gtTop1,
            gtK: gtSets,
            k: k
        )

        // 10% selective mask filter (u64 block-skip)
        let maskWords = (count + 63) / 64
        var sparseMask = [UInt64](repeating: 0, count: maskWords)
        for w in stride(from: 0, to: maskWords, by: 10) { sparseMask[w] = ~0 }
        var maskTimes: [Double] = []
        for q in queryVecs {
            let dt = clock.measure {
                _ = try? tq4SMMLA.search(query: q, topK: k, mode: .full(rescoreFactor: 4), allowMask: sparseMask)
            }
            maskTimes.append(ms(dt))
        }
        reportRow("TQ 4-bit SMMLA (10% block-skip mask)", bytes: tq4SMMLA.memoryBytes, times: maskTimes, r1: 1, r10: 1)

        // Single add + O(1) remove micro-latency
        var mut = tq4SMMLA
        let addDt = clock.measure {
            for i in 0 ..< 200 { _ = try? mut.add(queryVecs[i % nq]) }
        }
        let remDt = clock.measure {
            for id in UInt64(0) ..< 200 { _ = mut.remove(id: id) }
        }
        print(
            String(
                format: "  Mutations (N=%d, D=%d): add=%.1f µs/vec | remove=%.1f µs/op",
                count,
                dim,
                ms(addDt) * 1000.0 / 200.0,
                ms(remDt) * 1000.0 / 200.0
            )
        )
    }

    private static func benchTQ(
        _ label: String,
        idx: TurboQuantIndex,
        mode: TurboQuantSearchMode,
        queries: [[Float]],
        gt1: [Int],
        gtK: [Set<Int>],
        k: Int
    ) throws {
        let clock = ContinuousClock()
        var times: [Double] = []
        var r1 = 0.0
        var r10 = 0.0
        for (qi, q) in queries.enumerated() {
            var hits: [VectorSearchHit] = []
            let dt = clock.measure { hits = (try? idx.search(query: q, topK: k, mode: mode)) ?? [] }
            times.append(ms(dt))
            if hits.first.map({ Int($0.id) }) == gt1[qi] { r1 += 1 }
            r10 += Double(Set(hits.map { Int($0.id) }).intersection(gtK[qi]).count) / Double(k)
        }
        reportRow(
            label,
            bytes: idx.memoryBytes,
            times: times,
            r1: r1 / Double(queries.count),
            r10: r10 / Double(queries.count)
        )
    }

    private static func reportRow(_ label: String, bytes: Int, times: [Double], r1: Double, r10: Double) {
        let s = times.sorted()
        let p50 = s[s.count / 2]
        let p95 = s[min(s.count - 1, Int(Double(s.count) * 0.95))]
        let mib = Double(bytes) / (1024.0 * 1024.0)
        print(
            label.padding(toLength: 36, withPad: " ", startingAt: 0)
                + String(format: " %5.1f  %7.2f  %7.2f  %6.1f%% %6.1f%%", mib, p50, p95, r1 * 100, r10 * 100)
        )
    }

    private static func ms(_ d: Duration) -> Double {
        Double(d.components.seconds) * 1_000.0 + Double(d.components.attoseconds) * 1e-15
    }

    private static func generate(
        count: Int,
        queries: Int,
        dim: Int,
        mode: Distribution,
        rng: inout SplitMix64
    ) -> ([[Float]], [[Float]]) {
        func nextSigned() -> Float {
            Float(Int64(bitPattern: rng.next() >> 1) % 2001 - 1000) / 1000.0
        }
        switch mode {
            case .anisotropic:
                let bias = (0 ..< dim).map { Float(0.65) + ($0 % 7 == 0 ? Float(0.8) : 0) }
                func makeOne() -> [Float] {
                    var v = (0 ..< dim).map { bias[$0] + nextSigned() * 0.25 }
                    VectorMath.normalizeInPlace(&v)
                    return v
                }
                return ((0 ..< count).map { _ in makeOne() }, (0 ..< queries).map { _ in makeOne() })
            case .matryoshka:
                let decay = (0 ..< dim).map { expf(-2.5 * Float($0) / Float(dim - 1)) }
                let centers = (0 ..< 64).map { _ in (0 ..< dim).map { nextSigned() * decay[$0] } }
                func makeOne() -> [Float] {
                    let ctr = centers[Int(rng.next() % 64)]
                    var v = (0 ..< dim).map { ctr[$0] + nextSigned() * 0.35 * decay[$0] }
                    VectorMath.normalizeInPlace(&v)
                    return v
                }
                return ((0 ..< count).map { _ in makeOne() }, (0 ..< queries).map { _ in makeOne() })
        }
    }
}
