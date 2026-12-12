import AemiSearch
import Testing

@Suite("BM25F & Static Prefix Shards")
struct BM25FIndexTests {
    @Test("BM25F ranks title match strictly above body-only match and exports prefix shards")
    func bm25fRankingAndShards() {
        var index = BM25FIndex()
        index.add(
            BM25FIndex.Document(
                id: "/body-mention",
                fields: [
                    "title": "Release Notes",
                    "body":
                        "This page mentions cascade once in a long paragraph about static site generation and Swift macros."
                ],
                metadata: ["path": "/body-mention"]
            )
        )
        index.add(
            BM25FIndex.Document(
                id: "/title-match",
                fields: [
                    "title": "CSS Cascade Optimizer",
                    "tags": "css cascade",
                    "body": "Graph closure optimization."
                ],
                metadata: ["path": "/title-match"]
            )
        )

        let hits = index.search("cascade")
        #expect(hits.count == 2)
        #expect(hits[0].id == "/title-match")
        #expect(hits[0].score > hits[1].score)

        let snapshot = index.buildStaticSnapshot(prefixLength: 2)
        #expect(snapshot.documents.count == 2)
        let caShard = snapshot.shards.first { $0.prefix == "ca" }
        #expect(caShard != nil)
        let cascadePostings = caShard?.postingsByTerm["cascade"]
        #expect(cascadePostings?.count == 2)
        #expect(cascadePostings?.first?.documentIndex == 1)
    }
}
