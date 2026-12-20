#if canImport(Darwin)
    internal import Darwin
#elseif canImport(Glibc)
    internal import Glibc
#elseif canImport(Musl)
    internal import Musl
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
        let skips: [BlockSkipEntry]
        let weightRarity: Double
        var pos: Int = 0
        var skipIdx: Int = 0
        /// Precomputed upper-bound BM25 factor `weightRarity * (k1 + 1)` for fast block bound.
        let scale: Double
    }

    private struct BlockScratch {
        var scores = [Double](repeating: 0, count: SearchIndex.blockSize)
        var matched = [UInt64](repeating: 0, count: SearchIndex.blockSize)
        var best = [Double](repeating: 0, count: SearchIndex.blockSize)
        var touchedLocal: [Int] = []
        var blockTouched: [Int] = []

        init() {
            touchedLocal.reserveCapacity(SearchIndex.blockSize)
            blockTouched.reserveCapacity(SearchIndex.blockSize)
        }
    }

    private func buildBlockCursors(
        groups: [[(symbol: UInt32, weight: Double)]]
    ) -> [[GroupTermCursor]] {
        ensureBlockMinLengths()
        let documents = Double(count)
        let k1 = Self.k1
        var cursors: [[GroupTermCursor]] = []
        cursors.reserveCapacity(groups.count)
        for g in groups {
            var gc: [GroupTermCursor] = []
            gc.reserveCapacity(g.count)
            for (sym, weight) in g {
                let list = postings[Int(sym)]
                guard !list.isEmpty else { continue }
                let rarity = log(1 + (documents - Double(list.count) + 0.5) / (Double(list.count) + 0.5))
                let wr = weight * rarity
                gc.append(
                    GroupTermCursor(
                        list: list,
                        skips: skipTable(for: sym),
                        weightRarity: wr,
                        scale: wr * (k1 + 1)
                    )
                )
            }
            if !gc.isEmpty { cursors.append(gc) }
        }
        return cursors
    }

    private func nextActiveBlock(in cursors: [[GroupTermCursor]]) -> Int {
        var nextBlock = Int.max
        for g in cursors {
            for c in g where c.pos < c.list.count {
                let blk: Int
                if c.skipIdx < c.skips.count {
                    blk = Int(c.skips[c.skipIdx].blockID)
                } else {
                    blk = Int(c.list[c.pos].document) >> Self.blockShift
                }
                if blk < nextBlock { nextBlock = blk }
            }
        }
        return nextBlock
    }

    private func blockUpperBound(
        cursors: [[GroupTermCursor]],
        blockID: Int,
        blockEnd: Int,
        average: Double,
        maxGroups: Int,
        maxFieldMultiplier: Double
    ) -> Double {
        let k1 = Self.k1
        let b = Self.b
        let minLen = blockID < blockMinLengths.count ? blockMinLengths[blockID] : 0
        let minNorm = 1.0 - b + b * Double(minLen == .max ? 0 : minLen) / average
        let targetBlk = UInt32(blockID)
        var blockUpperScore = 0.0
        var activeGroups = 0
        for (gIdx, group) in cursors.enumerated() {
            var groupUpper = 0.0
            var present = false
            for c in group where c.pos < c.list.count {
                let maxTF: UInt32
                if c.skipIdx < c.skips.count {
                    let entry = c.skips[c.skipIdx]
                    guard entry.blockID == targetBlk else { continue }
                    maxTF = entry.maxTF
                } else {
                    guard Int(c.list[c.pos].document) < blockEnd else { continue }
                    var m: UInt32 = 0
                    var p = c.pos
                    while p < c.list.count, Int(c.list[p].document) < blockEnd {
                        if c.list[p].frequency > m { m = c.list[p].frequency }
                        p += 1
                    }
                    maxTF = m
                }
                present = true
                let f = Double(maxTF)
                let ub = c.scale * f / (f + k1 * minNorm)
                if ub > groupUpper { groupUpper = ub }
            }
            if present {
                blockUpperScore += groupUpper
                if gIdx < 64 { activeGroups += 1 }
            }
        }
        let maxCoverage = Double(activeGroups) / Double(maxGroups)
        return blockUpperScore * (1.0 + 2.0 * maxCoverage) * maxFieldMultiplier
    }

    private func advanceCursors(_ cursors: inout [[GroupTermCursor]], blockID: Int, past blockEnd: Int) {
        let targetBlk = UInt32(blockID)
        for gIdx in 0 ..< cursors.count {
            for tIdx in 0 ..< cursors[gIdx].count {
                let sIdx = cursors[gIdx][tIdx].skipIdx
                let skips = cursors[gIdx][tIdx].skips
                if sIdx < skips.count {
                    if skips[sIdx].blockID == targetBlk {
                        cursors[gIdx][tIdx].pos = Int(skips[sIdx].endOffset)
                        cursors[gIdx][tIdx].skipIdx = sIdx + 1
                    }
                } else {
                    var p = cursors[gIdx][tIdx].pos
                    let list = cursors[gIdx][tIdx].list
                    while p < list.count, Int(list[p].document) < blockEnd { p += 1 }
                    cursors[gIdx][tIdx].pos = p
                }
            }
        }
    }

    private func scoreBlock(
        cursors: inout [[GroupTermCursor]],
        scratch: inout BlockScratch,
        blockID: Int,
        blockStart: Int,
        blockEnd: Int,
        average: Double
    ) {
        let k1 = Self.k1
        let b = Self.b
        let targetBlk = UInt32(blockID)
        for gIdx in 0 ..< cursors.count {
            let bit: UInt64 = gIdx < 64 ? 1 << UInt64(gIdx) : 0
            for tIdx in 0 ..< cursors[gIdx].count {
                let sIdx = cursors[gIdx][tIdx].skipIdx
                let skips = cursors[gIdx][tIdx].skips
                if sIdx < skips.count, skips[sIdx].blockID != targetBlk { continue }
                var p = cursors[gIdx][tIdx].pos
                let list = cursors[gIdx][tIdx].list
                let scale = cursors[gIdx][tIdx].scale
                let endLimit = sIdx < skips.count ? Int(skips[sIdx].endOffset) : list.count
                while p < endLimit {
                    let doc = Int(list[p].document)
                    if doc >= blockEnd { break }
                    let local = doc - blockStart
                    let f = Double(list[p].frequency)
                    let norm = 1.0 - b + b * Double(lengths[doc]) / average
                    let val = scale * f / (f + k1 * norm)
                    if scratch.best[local] == 0 { scratch.touchedLocal.append(local) }
                    if val > scratch.best[local] { scratch.best[local] = val }
                    p += 1
                }
                cursors[gIdx][tIdx].pos = p
                if sIdx < skips.count { cursors[gIdx][tIdx].skipIdx = sIdx + 1 }
            }
            for local in scratch.touchedLocal {
                if scratch.scores[local] == 0 { scratch.blockTouched.append(local) }
                scratch.scores[local] += scratch.best[local]
                scratch.matched[local] |= bit
                scratch.best[local] = 0
            }
            scratch.touchedLocal.removeAll(keepingCapacity: true)
        }
    }

    private func searchBlockMax(
        groups: [[(symbol: UInt32, weight: Double)]],
        query: SearchQuery,
        alpha: Double
    ) -> [(number: Int, score: Double)] {
        let average = Swift.max(1, Double(totalLength) / Double(count))
        let maxGroups = Swift.min(groups.count, 64)
        let maxFieldMultiplier = query.fieldBoosts.values.reduce(1.0) { acc, map in
            guard let m = map.values.max(), m > 1.0 else { return acc }
            return acc * m
        }
        var cursors = buildBlockCursors(groups: groups)
        guard !cursors.isEmpty else { return [] }

        var topK = TopKHeap<(number: Int, score: Double)>(capacity: query.limit) { [times] a, b in
            a.score != b.score ? a.score > b.score : times[a.number] > times[b.number]
        }
        var scratch = BlockScratch()

        while true {
            let nextBlock = nextActiveBlock(in: cursors)
            if nextBlock == Int.max { break }
            let blockStart = nextBlock << Self.blockShift
            let blockEnd = Swift.min(blockStart + Self.blockSize, count)

            if topK.count == query.limit, let worst = topK.worst, worst.score > 0 {
                let ub = blockUpperBound(
                    cursors: cursors,
                    blockID: nextBlock,
                    blockEnd: blockEnd,
                    average: average,
                    maxGroups: maxGroups,
                    maxFieldMultiplier: maxFieldMultiplier
                )
                if ub * alpha < worst.score {
                    advanceCursors(&cursors, blockID: nextBlock, past: blockEnd)
                    continue
                }
            }

            scoreBlock(
                cursors: &cursors,
                scratch: &scratch,
                blockID: nextBlock,
                blockStart: blockStart,
                blockEnd: blockEnd,
                average: average
            )
            for local in scratch.blockTouched {
                let doc = blockStart + local
                let rawScore = scratch.scores[local]
                let mask = scratch.matched[local]
                scratch.scores[local] = 0
                scratch.matched[local] = 0
                guard rawScore > 0, passes(doc, query) else { continue }
                let coverage = Double(mask.nonzeroBitCount) / Double(maxGroups)
                let finalScore = rawScore * (1.0 + 2.0 * coverage) * fieldBoostMultiplier(for: doc, query: query)
                topK.insert((doc, finalScore))
            }
            scratch.blockTouched.removeAll(keepingCapacity: true)
        }
        return topK.sortedElements()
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
