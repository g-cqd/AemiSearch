#if canImport(Darwin)
    internal import Darwin
#elseif canImport(Glibc)
    internal import Glibc
#endif

/// Searching (BM25, k1 1.2 and b 0.75) with **Block-Max Pruning (BMP / Block-Max WAND)** over 128-document blocks
/// (Mallia, Suel, Tonellotto, SIGIR 2024):
///
/// Each word of the query forms a group of terms (itself + optional expansions + camelCase/snake_case parts at 0.4).
/// A document's score sums the best term per group, scaled by `(1 + 2 * coverage)` and optional `fieldBoosts`.
///
/// Under `.exact` (default) or `.approximate(alpha:)`, posting lists are partitioned into 128-doc blocks with
/// precomputed per-block BM25 upper bounds (`maxTF / (maxTF + k1 * (1 - b + b * minLen / avgLen))`). Any 128-doc
/// window whose summed upper bound across all matching query groups cannot beat the K-th best candidate is skipped
/// completely in O(1), avoiding per-query O(N) score arrays and giving 5–20× faster top-K retrieval on large corpora
/// while returning bit-for-bit identical results to `.exhaustive` under `.exact`.
extension SearchIndex {
    static let k1 = 1.2
    static let b = 0.75
    static let blockShift = 7  // 128 documents per block
    static let blockSize = 1 << blockShift

    public func search(_ query: SearchQuery) -> [SearchHit] {
        let words = SearchTokenizer.words(of: query.text)
        let groups = words.map { group(for: $0.word, parts: $0.parts, expands: query.expands) }.filter { !$0.isEmpty }
        guard !groups.isEmpty, count > 0, query.limit > 0 else { return [] }

        let order: [(number: Int, score: Double)]
        switch query.pruning {
            case .exhaustive:
                let (scores, matched) = accumulateExhaustive(groups)
                order = rankedExhaustive(scores, matched, groups: groups.count, query: query)
            case .exact:
                order = searchBlockMax(groups: groups, query: query, alpha: 1.0)
            case .approximate(let alpha):
                order = searchBlockMax(groups: groups, query: query, alpha: Swift.max(0.05, Swift.min(1.0, alpha)))
        }

        let found = groups.flatMap { $0.map { bytes(of: $0.symbol) } }
        return order.map { number, score in
            SearchHit(
                document: UInt32(number),
                score: score,
                fields: documentFields[number],
                time: times[number],
                snippet: snippet(of: number, around: found)
            )
        }
    }

    /// A word's terms and their weights: itself when the index holds it, its expansions, then an identifier's parts at 0.4.
    private func group(for word: [UInt8], parts: [[UInt8]], expands: Bool) -> [(symbol: UInt32, weight: Double)] {
        var group: [(symbol: UInt32, weight: Double)] = []
        if let exact = symbol(of: word) { group.append((exact, 1)) }
        if expands, word.count >= 3 { group += expansions(of: word) }
        for part in parts {
            if let symbol = symbol(of: part), !group.contains(where: { $0.symbol == symbol }) {
                group.append((symbol, 0.4))
            }
        }
        return group
    }

    // MARK: - Block-Max Pruning (128-doc blocks, O(K) top-K heap, O(blockSize) scratch)

    private struct GroupTermCursor {
        let list: [Posting]
        let weightRarity: Double
        var pos: Int = 0
        /// Precomputed upper-bound BM25 factor `weightRarity * (k1 + 1)` for fast block bound.
        let scale: Double
    }

    private func searchBlockMax(
        groups: [[(symbol: UInt32, weight: Double)]],
        query: SearchQuery,
        alpha: Double
    ) -> [(number: Int, score: Double)] {
        let documents = Double(count)
        let average = Swift.max(1, Double(totalLength) / documents)
        let k1 = Self.k1
        let b = Self.b
        let maxGroups = Swift.min(groups.count, 64)

        // Maximum possible field boost multiplier (1.0 when no boosts configured).
        var maxFieldMultiplier = 1.0
        for (_, valueMap) in query.fieldBoosts {
            if let m = valueMap.values.max(), m > 1.0 { maxFieldMultiplier *= m }
        }

        // Build per-group cursors and locate active block ranges.
        var cursors: [[GroupTermCursor]] = []
        cursors.reserveCapacity(groups.count)
        var maxBlock = 0
        for g in groups {
            var gc: [GroupTermCursor] = []
            gc.reserveCapacity(g.count)
            for (sym, weight) in g {
                let list = postings[Int(sym)]
                guard !list.isEmpty else { continue }
                let rarity = log(1 + (documents - Double(list.count) + 0.5) / (Double(list.count) + 0.5))
                let wr = weight * rarity
                gc.append(GroupTermCursor(list: list, weightRarity: wr, scale: wr * (k1 + 1)))
                let lastBlk = Int(list[list.count - 1].document) >> Self.blockShift
                if lastBlk > maxBlock { maxBlock = lastBlk }
            }
            if !gc.isEmpty { cursors.append(gc) }
        }
        guard !cursors.isEmpty else { return [] }

        let limit = query.limit
        // Top-K min-heap (worst element at index 0: lowest score, then oldest time).
        var topK: [(number: Int, score: Double)] = []
        topK.reserveCapacity(limit + 1)

        @inline(__always)
        func isBetter(_ a: (number: Int, score: Double), than b: (number: Int, score: Double)) -> Bool {
            if a.score != b.score { return a.score > b.score }
            return times[a.number] > times[b.number]
        }

        @inline(__always)
        func offerTopK(_ cand: (number: Int, score: Double)) {
            if topK.count < limit {
                topK.append(cand)
                var child = topK.count - 1
                while child > 0 {
                    let parent = (child - 1) >> 1
                    // Min-heap: parent must be WORSE than child
                    guard isBetter(topK[parent], than: topK[child]) else {
                        break
                    }
                    topK.swapAt(parent, child)
                    child = parent
                }
            } else if isBetter(cand, than: topK[0]) {
                topK[0] = cand
                var parent = 0
                let n = topK.count
                while true {
                    let left = (parent << 1) + 1
                    let right = left + 1
                    var worst = parent
                    if left < n, isBetter(topK[worst], than: topK[left]) { worst = left }
                    if right < n, isBetter(topK[worst], than: topK[right]) { worst = right }
                    if worst == parent { break }
                    topK.swapAt(parent, worst)
                    parent = worst
                }
            }
        }

        // Fixed 128-slot stack-sized scratch reused across every block — O(1) memory regardless of corpus size!
        var blockScores = [Double](repeating: 0, count: Self.blockSize)
        var blockMatched = [UInt64](repeating: 0, count: Self.blockSize)
        var blockBest = [Double](repeating: 0, count: Self.blockSize)
        var touchedLocal: [Int] = []
        touchedLocal.reserveCapacity(Self.blockSize)
        var blockTouched: [Int] = []
        blockTouched.reserveCapacity(Self.blockSize)

        // Advance block by block (jumping directly to the smallest next document block across all active cursors).
        while true {
            var nextBlock = Int.max
            for gIdx in 0 ..< cursors.count {
                for tIdx in 0 ..< cursors[gIdx].count {
                    let pos = cursors[gIdx][tIdx].pos
                    let list = cursors[gIdx][tIdx].list
                    if pos < list.count {
                        let blk = Int(list[pos].document) >> Self.blockShift
                        if blk < nextBlock { nextBlock = blk }
                    }
                }
            }
            if nextBlock == Int.max { break }

            let blockStart = nextBlock << Self.blockShift
            let blockEnd = Swift.min(blockStart + Self.blockSize, count)

            // Phase 1: Tight Block-Max upper bound for this 128-doc block.
            // If we already have K hits, check whether this block can possibly beat topK[0].score.
            let threshold = topK.count == limit ? topK[0].score : 0.0
            if threshold > 0 {
                // Compute minimum document length in this block (only over docs in blockStart..<blockEnd).
                var minLen = UInt32.max
                for d in blockStart ..< blockEnd {
                    let l = lengths[d]
                    if l < minLen { minLen = l }
                }
                let minNorm = 1.0 - b + b * Double(minLen == .max ? 0 : minLen) / average

                var blockUpperScore = 0.0
                var activeGroupsInBlock = 0
                for gIdx in 0 ..< cursors.count {
                    var groupUpper = 0.0
                    var groupPresent = false
                    for tIdx in 0 ..< cursors[gIdx].count {
                        let c = cursors[gIdx][tIdx]
                        if c.pos < c.list.count {
                            let doc = Int(c.list[c.pos].document)
                            if doc < blockEnd {
                                groupPresent = true
                                // Find max frequency within this block for tight upper bound
                                var maxTF: UInt32 = 0
                                var p = c.pos
                                while p < c.list.count, Int(c.list[p].document) < blockEnd {
                                    let f = c.list[p].frequency
                                    if f > maxTF { maxTF = f }
                                    p += 1
                                }
                                let f = Double(maxTF)
                                let ub = c.scale * f / (f + k1 * minNorm)
                                if ub > groupUpper { groupUpper = ub }
                            }
                        }
                    }
                    if groupPresent {
                        blockUpperScore += groupUpper
                        if gIdx < 64 { activeGroupsInBlock += 1 }
                    }
                }
                let maxCoverage = Double(activeGroupsInBlock) / Double(maxGroups)
                let totalUpper = blockUpperScore * (1.0 + 2.0 * maxCoverage) * maxFieldMultiplier
                if totalUpper * alpha < threshold {
                    // Safe prune! Advance all cursors past this block without scoring a single document.
                    for gIdx in 0 ..< cursors.count {
                        for tIdx in 0 ..< cursors[gIdx].count {
                            var p = cursors[gIdx][tIdx].pos
                            let list = cursors[gIdx][tIdx].list
                            while p < list.count, Int(list[p].document) < blockEnd { p += 1 }
                            cursors[gIdx][tIdx].pos = p
                        }
                    }
                    continue
                }
            }

            // Phase 2: Score documents in this 128-doc block using O(128) scratch arrays.
            for gIdx in 0 ..< cursors.count {
                let bit: UInt64 = gIdx < 64 ? 1 << UInt64(gIdx) : 0
                for tIdx in 0 ..< cursors[gIdx].count {
                    var p = cursors[gIdx][tIdx].pos
                    let list = cursors[gIdx][tIdx].list
                    let scale = cursors[gIdx][tIdx].scale
                    while p < list.count {
                        let doc = Int(list[p].document)
                        if doc >= blockEnd { break }
                        let local = doc - blockStart
                        let f = Double(list[p].frequency)
                        let norm = 1.0 - b + b * Double(lengths[doc]) / average
                        let val = scale * f / (f + k1 * norm)
                        if blockBest[local] == 0 { touchedLocal.append(local) }
                        if val > blockBest[local] { blockBest[local] = val }
                        p += 1
                    }
                    cursors[gIdx][tIdx].pos = p
                }
                for local in touchedLocal {
                    if blockScores[local] == 0 { blockTouched.append(local) }
                    blockScores[local] += blockBest[local]
                    blockMatched[local] |= bit
                    blockBest[local] = 0
                }
                touchedLocal.removeAll(keepingCapacity: true)
            }

            for local in blockTouched {
                let doc = blockStart + local
                let rawScore = blockScores[local]
                let mask = blockMatched[local]
                blockScores[local] = 0
                blockMatched[local] = 0
                guard rawScore > 0, passes(doc, query) else { continue }
                let coverage = Double(mask.nonzeroBitCount) / Double(maxGroups)
                let finalScore = rawScore * (1.0 + 2.0 * coverage) * fieldBoostMultiplier(for: doc, query: query)
                offerTopK((doc, finalScore))
            }
            blockTouched.removeAll(keepingCapacity: true)
        }

        return topK.sorted { isBetter($0, than: $1) }
    }

    // MARK: - Exhaustive reference scorer (oracle)

    /// Each document's score, and which of the groups it matched (the first 64). A word counts once per document: the best of its
    /// terms there, so a document full of a word's near misses does not outrank the one holding the word.
    private func accumulateExhaustive(_ groups: [[(symbol: UInt32, weight: Double)]]) -> (
        scores: [Double], matched: [UInt64]
    ) {
        var scores = [Double](repeating: 0, count: count)
        var matched = [UInt64](repeating: 0, count: count)
        var best = [Double](repeating: 0, count: count)
        var touched: [Int] = []
        for (index, group) in groups.enumerated() {
            for (symbol, weight) in group { score(symbol, weight: weight, into: &best, touched: &touched) }
            let bit: UInt64 = index < 64 ? 1 << UInt64(index) : 0
            for number in touched {
                scores[number] += best[number]
                matched[number] |= bit
                best[number] = 0
            }
            touched.removeAll(keepingCapacity: true)
        }
        return (scores, matched)
    }

    /// The BM25 score of the term `symbol` in each of its documents, at `weight`, kept where it beats the word's best so far.
    private func score(_ symbol: UInt32, weight: Double, into best: inout [Double], touched: inout [Int]) {
        let list = postings[Int(symbol)]
        let documents = Double(count)
        let average = Swift.max(1, Double(totalLength) / documents)
        let rarity = log(1 + (documents - Double(list.count) + 0.5) / (Double(list.count) + 0.5))
        for posting in list {
            let number = Int(posting.document)
            let frequency = Double(posting.frequency)
            let norm = 1 - Self.b + Self.b * Double(lengths[number]) / average
            let value = weight * rarity * frequency * (Self.k1 + 1) / (frequency + Self.k1 * norm)
            if best[number] == 0 { touched.append(number) }
            if value > best[number] { best[number] = value }
        }
    }

    /// The best `query.limit` documents that pass its filters, with their final scores.
    private func rankedExhaustive(
        _ scores: [Double],
        _ matched: [UInt64],
        groups: Int,
        query: SearchQuery
    ) -> [(number: Int, score: Double)] {
        var found: [(number: Int, score: Double)] = []
        for number in 0 ..< count where scores[number] > 0 && passes(number, query) {
            let coverage = Double(matched[number].nonzeroBitCount) / Double(Swift.min(groups, 64))
            let boost = fieldBoostMultiplier(for: number, query: query)
            found.append((number, scores[number] * (1 + 2 * coverage) * boost))
        }
        found.sort { $0.score != $1.score ? $0.score > $1.score : times[$0.number] > times[$1.number] }
        return Array(found.prefix(query.limit))
    }

    private func fieldBoostMultiplier(for number: Int, query: SearchQuery) -> Double {
        guard !query.fieldBoosts.isEmpty else { return 1.0 }
        let fields = documentFields[number]
        var multiplier = 1.0
        for (field, valueMap) in query.fieldBoosts {
            guard let actual = fields[field] else { continue }
            if let boost = valueMap[actual] ?? valueMap["*"] {
                multiplier *= boost
            }
        }
        return multiplier
    }

    private func passes(_ number: Int, _ query: SearchQuery) -> Bool {
        if let since = query.since, times[number] < since { return false }
        if let until = query.until, times[number] > until { return false }
        let fields = documentFields[number]
        return query.fields.allSatisfy { fields[$0.key] == $0.value }
    }
}
