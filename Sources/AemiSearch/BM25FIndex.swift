#if canImport(Darwin)
    internal import Darwin
#elseif canImport(Glibc)
    internal import Glibc
#elseif canImport(Musl)
    internal import Musl
#endif

/// Robertson & Zaragoza (FnTIR 2009) multi-field **BM25F** full-text ranking index and
/// prefix-sharded static search snapshot generator.
///
/// Unlike flat BM25 (which treats all text equally and applies post-hoc document multipliers),
/// BM25F computes a length-normalized weighted pseudo-term-frequency across named fields
/// (`title`, `headings`, `tags`, `body`):
///
///     tf_tilde(t, d) = sum_f w_f * tf(t, d, f) / ((1 - b_f) + b_f * |d_f| / avgdl_f)
///     score(t, d)    = idf(t) * tf_tilde(t, d) / (k1 + tf_tilde(t, d))
///
/// Additionally exports a **prefix-sharded static inverted index** (keyed by 2-character ASCII
/// prefix, quantized 16-bit scores) so static sites and edge Workers load only ~2–8 KiB per query
/// instead of a monolithic full-corpus JSON file.
public struct BM25FIndex: Sendable {
    /// Configuration for a single searchable text field.
    public struct FieldConfig: Sendable, Hashable {
        public let name: String
        public let weight: Double
        public let b: Double

        public init(name: String, weight: Double, b: Double = 0.75) {
            self.name = name
            self.weight = weight
            self.b = b
        }

        public static let standardWeb: [FieldConfig] = [
            FieldConfig(name: "title", weight: 3.5, b: 0.75),
            FieldConfig(name: "headings", weight: 2.2, b: 0.75),
            FieldConfig(name: "tags", weight: 2.5, b: 0.50),
            FieldConfig(name: "body", weight: 1.0, b: 0.75)
        ]
    }

    /// A multi-field document added to the BM25F index.
    public struct Document: Sendable, Hashable {
        public let id: String
        public let fields: [String: String]
        public let metadata: [String: String]

        public init(id: String, fields: [String: String], metadata: [String: String] = [:]) {
            self.id = id
            self.fields = fields
            self.metadata = metadata
        }
    }

    /// A ranked BM25F search hit.
    public struct Hit: Sendable, Hashable {
        public let documentIndex: Int
        public let id: String
        public let score: Double
        public let metadata: [String: String]

        public init(documentIndex: Int, id: String, score: Double, metadata: [String: String]) {
            self.documentIndex = documentIndex
            self.id = id
            self.score = score
            self.metadata = metadata
        }
    }

    /// Compact quantized posting `(docIndex, scoreQ16)` inside a static prefix shard.
    public struct QuantizedPosting: Sendable, Hashable {
        public let documentIndex: Int
        public let scoreQ16: UInt16

        public init(documentIndex: Int, scoreQ16: UInt16) {
            self.documentIndex = documentIndex
            self.scoreQ16 = scoreQ16
        }
    }

    /// One prefix shard (all terms sharing a 2-character lowercase prefix, e.g. `"sw"`).
    public struct StaticShard: Sendable, Hashable {
        public let prefix: String
        public let postingsByTerm: [String: [QuantizedPosting]]

        public init(prefix: String, postingsByTerm: [String: [QuantizedPosting]]) {
            self.prefix = prefix
            self.postingsByTerm = postingsByTerm
        }
    }

    /// Complete static sharded snapshot ready for serialization by an SSG or edge Worker.
    public struct StaticSnapshot: Sendable, Hashable {
        public let documents: [Document]
        public let shards: [StaticShard]
        public let maxScore: Double

        public init(documents: [Document], shards: [StaticShard], maxScore: Double) {
            self.documents = documents
            self.shards = shards
            self.maxScore = maxScore
        }
    }

    public let k1: Double
    public let fieldConfigs: [FieldConfig]
    private var documents: [Document] = []
    private var fieldLengths: [String: [Int]] = [:]
    private var fieldTotals: [String: Int] = [:]
    /// term -> [docIdx: [fieldName: tf]]
    private var postings: [String: [Int: [String: Int]]] = [:]

    public init(fieldConfigs: [FieldConfig] = FieldConfig.standardWeb, k1: Double = 1.2) {
        self.fieldConfigs = fieldConfigs
        self.k1 = k1
        for cfg in fieldConfigs {
            fieldLengths[cfg.name] = []
            fieldTotals[cfg.name] = 0
        }
    }

    public var count: Int { documents.count }

    /// Indexes `document` across all configured fields.
    public mutating func add(_ document: Document) {
        let docIdx = documents.count
        documents.append(document)
        for cfg in fieldConfigs {
            let text = document.fields[cfg.name] ?? ""
            let tokens = Self.tokenize(text)
            fieldLengths[cfg.name, default: []].append(tokens.count)
            fieldTotals[cfg.name, default: 0] += tokens.count
            for token in tokens {
                postings[token, default: [:]][docIdx, default: [:]][cfg.name, default: 0] += 1
            }
        }
    }

    /// Executes a BM25F query and returns up to `limit` hits ranked by descending BM25F score.
    public func search(_ query: String, limit: Int = 20) -> [Hit] {
        guard limit > 0, !documents.isEmpty else { return [] }
        let queryTerms = Array(Set(Self.tokenize(query)))
        guard !queryTerms.isEmpty else { return [] }

        let n = Double(documents.count)
        let avgLengths = averageFieldLengths()
        var scores: [Int: Double] = [:]

        for term in queryTerms {
            guard let docMap = postings[term], !docMap.isEmpty else { continue }
            let df = Double(docMap.count)
            let idf = log(((n - df + 0.5) / (df + 0.5)) + 1.0)
            for (docIdx, fieldTFs) in docMap {
                let pseudoTF = computePseudoTF(docIdx: docIdx, fieldTFs: fieldTFs, avgLengths: avgLengths)
                guard pseudoTF > 0 else { continue }
                let termScore = idf * (pseudoTF / (k1 + pseudoTF))
                scores[docIdx, default: 0.0] += termScore
            }
        }

        let ranked = scores.sorted { a, b in
            if a.value != b.value { return a.value > b.value }
            return a.key < b.key
        }
        return ranked.prefix(limit)
            .map { docIdx, score in
                let doc = documents[docIdx]
                return Hit(documentIndex: docIdx, id: doc.id, score: score, metadata: doc.metadata)
            }
    }

    /// Exports a prefix-sharded static snapshot with 16-bit quantized BM25F term scores.
    ///
    /// Each shard holds all terms sharing a `prefixLength`-character lowercase prefix (default `2`),
    /// sorted deterministically for reproducible builds and optimal CDN/browser caching.
    public func buildStaticSnapshot(prefixLength: Int = 2) -> StaticSnapshot {
        guard !documents.isEmpty else {
            return StaticSnapshot(documents: [], shards: [], maxScore: 0)
        }
        let n = Double(documents.count)
        let avgLengths = averageFieldLengths()
        let pLen = max(1, prefixLength)

        // Pass 1: compute raw per-(term, doc) BM25F scores and global max for 16-bit quantization.
        var rawByTerm: [String: [(Int, Double)]] = [:]
        var maxScore = 0.0
        for (term, docMap) in postings where !docMap.isEmpty {
            let df = Double(docMap.count)
            let idf = log(((n - df + 0.5) / (df + 0.5)) + 1.0)
            var entries: [(Int, Double)] = []
            entries.reserveCapacity(docMap.count)
            for (docIdx, fieldTFs) in docMap {
                let pseudoTF = computePseudoTF(docIdx: docIdx, fieldTFs: fieldTFs, avgLengths: avgLengths)
                guard pseudoTF > 0 else { continue }
                let score = idf * (pseudoTF / (k1 + pseudoTF))
                if score > maxScore { maxScore = score }
                entries.append((docIdx, score))
            }
            if !entries.isEmpty {
                entries.sort { a, b in
                    if a.1 != b.1 { return a.1 > b.1 }
                    return a.0 < b.0
                }
                rawByTerm[term] = entries
            }
        }

        // Pass 2: quantize to UInt16 and bucket by prefix.
        let scale = maxScore > 0 ? (65535.0 / maxScore) : 0.0
        var shardMap: [String: [String: [QuantizedPosting]]] = [:]
        for (term, entries) in rawByTerm {
            let prefix = String(term.prefix(pLen))
            let quantized = entries.map { docIdx, score in
                let q = UInt16(min(65535.0, max(1.0, (score * scale).rounded())))
                return QuantizedPosting(documentIndex: docIdx, scoreQ16: q)
            }
            shardMap[prefix, default: [:]][term] = quantized
        }

        let shards = shardMap.keys.sorted()
            .map { prefix in
                StaticShard(prefix: prefix, postingsByTerm: shardMap[prefix] ?? [:])
            }
        return StaticSnapshot(documents: documents, shards: shards, maxScore: maxScore)
    }

    private func averageFieldLengths() -> [String: Double] {
        let denom = Double(max(1, documents.count))
        var out: [String: Double] = [:]
        for cfg in fieldConfigs {
            let total = Double(fieldTotals[cfg.name] ?? 0)
            out[cfg.name] = max(1.0, total / denom)
        }
        return out
    }

    private func computePseudoTF(
        docIdx: Int,
        fieldTFs: [String: Int],
        avgLengths: [String: Double]
    ) -> Double {
        var total = 0.0
        for cfg in fieldConfigs {
            guard let tf = fieldTFs[cfg.name], tf > 0 else { continue }
            let dl = Double(fieldLengths[cfg.name]?[docIdx] ?? 0)
            let avgdl = avgLengths[cfg.name] ?? 1.0
            let norm = (1.0 - cfg.b) + cfg.b * (dl / avgdl)
            total += cfg.weight * (Double(tf) / max(1e-9, norm))
        }
        return total
    }

    static func tokenize(_ text: String) -> [String] {
        let words = SearchTokenizer.words(of: text)
        var out: [String] = []
        out.reserveCapacity(words.count)
        for item in words {
            let w = String(decoding: item.word, as: UTF8.self)
            if !w.isEmpty { out.append(w) }
            for part in item.parts {
                let p = String(decoding: part, as: UTF8.self)
                if !p.isEmpty && p != w { out.append(p) }
            }
        }
        return out
    }
}
