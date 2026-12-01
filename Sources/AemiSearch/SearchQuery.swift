/// How `SearchIndex` prunes non-competitive posting blocks during top-K BM25 retrieval.
public enum SearchPruningMode: Sendable, Equatable {
    /// Exact Block-Max WAND / BMP (`alpha = 1.0`, Mallia et al. SIGIR 2024): skips entire 128-doc blocks whose
    /// summed upper bounds cannot beat the K-th best candidate while guaranteeing 100% identical top-K results.
    case exact
    /// Approximate Block-Max Pruning (`0 < alpha < 1`, Mallia et al. SIGIR 2024): aggressively prunes blocks
    /// whose upper bound × `alpha` cannot enter the top-K, trading a small recall margin for extra speed.
    case approximate(alpha: Double)
    /// Exhaustive posting scan (useful as a differential oracle in tests & benchmarks).
    case exhaustive
}

/// A search: its words, the fields a document must have, a time window, how many hits, whether to forgive typos,
/// optional BM25F-style field boosts, and configurable dynamic block-max pruning strategy.
public struct SearchQuery: Sendable, Equatable {
    public var text: String
    /// Each field must equal its value.
    public var fields: [String: String]
    public var since: Int64?
    public var until: Int64?
    public var limit: Int
    /// Whether a word also finds the terms it is part of, and those one or two edits away.
    public var expands: Bool
    /// Optional per-field multiplicative boosts (`fieldName: [fieldValue: multiplier]`, or `fieldName: ["*": boost]`
    /// for presence). Enables BM25F-style ranking boosts (e.g. boosting symbol kind / title matches).
    public var fieldBoosts: [String: [String: Double]]
    /// Block-Max dynamic pruning mode (default `.exact` — provably identical to `.exhaustive`).
    public var pruning: SearchPruningMode

    public init(
        _ text: String,
        fields: [String: String] = [:],
        since: Int64? = nil,
        until: Int64? = nil,
        limit: Int = 20,
        expands: Bool = true,
        fieldBoosts: [String: [String: Double]] = [:],
        pruning: SearchPruningMode = .exact
    ) {
        self.text = text
        self.fields = fields
        self.since = since
        self.until = until
        self.limit = limit
        self.expands = expands
        self.fieldBoosts = fieldBoosts
        self.pruning = pruning
    }
}
