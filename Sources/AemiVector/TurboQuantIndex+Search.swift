internal import AemiKernel
internal import AemiKernels

#if canImport(Darwin)
    internal import Darwin
#elseif canImport(Glibc)
    internal import Glibc
#elseif canImport(Musl)
    internal import Musl
#endif
#if canImport(Dispatch)
    internal import Dispatch
    internal import Synchronization
#endif

extension TurboQuantIndex {
    struct QueryBitPlanes4 {
        let planes: [UInt8]
        let qMin: Float
        let delta: Float
        let qSum: Float
    }

    struct LUTScoreInput {
        let luts: [UInt8]
        let scale: Float
        let bias: Float
        let is4Bit: Bool
    }

    /// Searches for the `topK` highest inner-product matches to `query`.
    public func search(
        query: [Float],
        topK: Int,
        mode: TurboQuantSearchMode = .full(),
        allowMask: [UInt64]? = nil,
        allowIDs: [UInt64]? = nil,
        backend: ExecutionBackend = .fastest
    ) throws(VectorQuantError) -> [VectorSearchHit] {
        guard query.count == dimension else {
            throw .dimensionMismatch(expected: dimension, actual: query.count)
        }
        guard count > 0, topK > 0 else { return [] }

        let resolvedMask = resolveMask(allowMask: allowMask, allowIDs: allowIDs)
        if let resolvedMask, resolvedMask.allSatisfy({ $0 == 0 }) {
            return []
        }

        let (qRot, qShift) = prepareQuery(query, backend: backend)
        switch mode {
            case .full(let rescoreFactor):
                return searchFull(
                    qRot: qRot,
                    qShift: qShift,
                    topK: topK,
                    rescoreFactor: rescoreFactor,
                    mask: resolvedMask,
                    backend: backend
                )
            case .staged(let shortlistFactor):
                guard hasSignPlane else {
                    return searchFull(
                        qRot: qRot,
                        qShift: qShift,
                        topK: topK,
                        rescoreFactor: 4,
                        mask: resolvedMask,
                        backend: backend
                    )
                }
                return searchStaged(
                    qRot: qRot,
                    qShift: qShift,
                    topK: topK,
                    shortlistFactor: shortlistFactor,
                    mask: resolvedMask,
                    backend: backend
                )
        }
    }

    /// Searches a batch of `queries` against the index. On ARMv8.6 `i8mm` 4-bit indexes in `.full` mode,
    /// scores query pairs `(2i, 2i+1)` in one memory sweep via `AemiKernels.turboQuantScoreU4SMMLABatch2`.
    public func searchBatch(
        queries: [[Float]],
        topK: Int,
        mode: TurboQuantSearchMode = .full(),
        allowMask: [UInt64]? = nil,
        allowIDs: [UInt64]? = nil,
        backend: ExecutionBackend = .fastest
    ) throws(VectorQuantError) -> [[VectorSearchHit]] {
        for q in queries where q.count != dimension {
            throw .dimensionMismatch(expected: dimension, actual: q.count)
        }
        guard !queries.isEmpty else { return [] }
        guard count > 0, topK > 0 else { return Array(repeating: [], count: queries.count) }

        let resolvedMask = resolveMask(allowMask: allowMask, allowIDs: allowIDs)
        if let resolvedMask, resolvedMask.allSatisfy({ $0 == 0 }) {
            return Array(repeating: [], count: queries.count)
        }

        guard usesVM8Layout, case .full(let rescoreFactor) = mode, queries.count >= 2 else {
            var results: [[VectorSearchHit]] = []
            results.reserveCapacity(queries.count)
            for q in queries {
                results.append(
                    try search(query: q, topK: topK, mode: mode, allowMask: resolvedMask, backend: backend)
                )
            }
            return results
        }

        let kb: AemiKernels.Backend = (backend == .scalar) ? .scalar : .fastest
        let isCentered = centroid != nil
        var results: [[VectorSearchHit]] = []
        results.reserveCapacity(queries.count)
        var scores0 = [Float](repeating: -.infinity, count: count)
        var scores1 = [Float](repeating: -.infinity, count: count)

        var idx = 0
        while idx + 1 < queries.count {
            let p0 = prepareQuery(queries[idx], backend: backend)
            let p1 = prepareQuery(queries[idx + 1], backend: backend)
            scorePairSMMLA(
                qRot0: p0.qRot,
                qRot1: p1.qRot,
                mask: resolvedMask,
                out0: &scores0,
                out1: &scores1,
                backend: kb
            )
            if isCentered {
                for v in 0 ..< count {
                    if scores0[v].isFinite { scores0[v] += dotCentroid[v] + p0.qShift }
                    if scores1[v].isFinite { scores1[v] += dotCentroid[v] + p1.qShift }
                }
            }
            results.append(
                finishFullScores(scores0, qRot: p0.qRot, qShift: p0.qShift, topK: topK, rescoreFactor: rescoreFactor)
            )
            results.append(
                finishFullScores(scores1, qRot: p1.qRot, qShift: p1.qShift, topK: topK, rescoreFactor: rescoreFactor)
            )
            idx += 2
        }
        if idx < queries.count {
            results.append(
                try search(query: queries[idx], topK: topK, mode: mode, allowMask: resolvedMask, backend: backend)
            )
        }
        return results
    }

    private func finishFullScores(
        _ scores: [Float],
        qRot: [Float],
        qShift: Float,
        topK: Int,
        rescoreFactor: Int
    ) -> [VectorSearchHit] {
        let shortlistCap = max(topK, rescoreFactor > 0 ? min(count, max(topK * rescoreFactor, 32)) : topK)
        let shortlisted = selectTopSlots(scores: scores, limit: shortlistCap)
        if rescoreFactor <= 0 || shortlisted.isEmpty {
            return shortlisted.prefix(topK).map { VectorSearchHit(id: externalIDs[$0.slot], score: $0.score) }
        }
        return rescoreSlots(shortlisted.map(\.slot), qRot: qRot, qShift: qShift, topK: topK)
    }

    private func resolveMask(allowMask: [UInt64]?, allowIDs: [UInt64]?) -> [UInt64]? {
        let wordCount = (count + 63) >> 6
        if let allowMask {
            if allowMask.count >= wordCount { return allowMask }
            return allowMask + repeatElement(0, count: wordCount - allowMask.count)
        }
        guard let allowIDs else { return nil }
        var bits = [UInt64](repeating: 0, count: wordCount)
        for id in allowIDs {
            if let slot = idToSlot[id] {
                bits[slot >> 6] |= UInt64(1) << UInt64(slot & 63)
            }
        }
        return bits
    }

    private func prepareQuery(_ query: [Float], backend: ExecutionBackend) -> (qRot: [Float], qShift: Float) {
        let d = dimension
        var qVec = [Float](repeating: 0, count: d)
        let qShift: Float
        if let c = centroid {
            var qDotC: Float = 0
            for i in 0 ..< d {
                let v = query[i]
                qDotC += v * c[i]
                qVec[i] = v - c[i]
            }
            qShift = qDotC - centroidNormSquared
        } else {
            qVec = query
            qShift = 0
        }
        var qRot = [Float](repeating: 0, count: d)
        var scratch = [Float](repeating: 0, count: d)
        rotation.applyScaled(from: qVec, scale: 1.0, into: &qRot, scratch: &scratch, backend: backend)
        return (qRot, qShift)
    }

    private func searchFull(
        qRot: [Float],
        qShift: Float,
        topK: Int,
        rescoreFactor: Int,
        mask: [UInt64]?,
        backend: ExecutionBackend
    ) -> [VectorSearchHit] {
        var scores = [Float](repeating: -.infinity, count: count)
        let kb: AemiKernels.Backend = (backend == .scalar) ? .scalar : .fastest

        if usesVM8Layout {
            scoreAllSMMLA(qRot: qRot, mask: mask, into: &scores, backend: kb)
        } else if bitWidth == 4 {
            scoreAllU4LUT(qRot: qRot, mask: mask, into: &scores, backend: kb)
        } else {
            scoreAllU2LUT(qRot: qRot, mask: mask, into: &scores, backend: kb)
        }

        if centroid != nil {
            for v in 0 ..< count where scores[v].isFinite {
                scores[v] += dotCentroid[v] + qShift
            }
        }

        let shortlistCap = max(topK, rescoreFactor > 0 ? min(count, max(topK * rescoreFactor, 32)) : topK)
        let shortlisted = selectTopSlots(scores: scores, limit: shortlistCap)
        if rescoreFactor <= 0 || shortlisted.isEmpty {
            return shortlisted.prefix(topK).map { VectorSearchHit(id: externalIDs[$0.slot], score: $0.score) }
        }
        return rescoreSlots(shortlisted.map(\.slot), qRot: qRot, qShift: qShift, topK: topK)
    }

    private func searchStaged(
        qRot: [Float],
        qShift: Float,
        topK: Int,
        shortlistFactor: Int,
        mask: [UInt64]?,
        backend: ExecutionBackend
    ) -> [VectorSearchHit] {
        let kb: AemiKernels.Backend = (backend == .scalar) ? .scalar : .fastest
        let qNorm = VectorMath.l2NormSquared(qRot).squareRoot()
        if qNorm <= 1e-12 {
            var scores = [Float](repeating: -.infinity, count: count)
            for v in 0 ..< count where slotAllowed(v, mask: mask) {
                scores[v] = (centroid != nil) ? (dotCentroid[v] + qShift) : 0
            }
            return selectTopSlots(scores: scores, limit: topK)
                .map { VectorSearchHit(id: externalIDs[$0.slot], score: $0.score) }
        }

        let qPlanes = buildQueryBitPlanes4(qRot: qRot, invNorm: 1.0 / qNorm)
        let invSqrtD = 1.0 / Float(dimension).squareRoot()
        let qBarLinearSum = Float(dimension) * qPlanes.qMin + qPlanes.delta * qPlanes.qSum
        let shortlistCap = min(count, max(topK * max(shortlistFactor, 2), 64))
        let scanQuery = SignScanQuery(
            planes: qPlanes.planes,
            qMin: qPlanes.qMin,
            delta: qPlanes.delta,
            qScale: qNorm * invSqrtD,
            qBarLinearSum: qBarLinearSum,
            qShift: qShift,
            limit: shortlistCap,
            mask: mask,
            backend: kb
        )
        let candidates = shortlistSign1Tiled(scanQuery)
        return rescoreSlots(candidates, qRot: qRot, qShift: qShift, topK: topK)
    }

    private struct SignScanQuery: Sendable {
        let planes: [UInt8]
        let qMin: Float
        let delta: Float
        let qScale: Float
        let qBarLinearSum: Float
        let qShift: Float
        let limit: Int
        let mask: [UInt64]?
        let backend: AemiKernels.Backend
    }

    private func shortlistSign1Tiled(_ query: SignScanQuery) -> [Int] {
        #if canImport(Dispatch)
            if count >= 32_768 {
                let shardCount = min(8, max(2, count / 32_768))
                // Align shard boundaries to 64 rows so `mask` bit-word indexing needs no shifting.
                let blocks = (count + 63) >> 6
                let blocksPerShard = (blocks + shardCount - 1) / shardCount
                let buckets = Mutex<[[(slot: Int, score: Float)]]>(Array(repeating: [], count: shardCount))
                DispatchQueue.concurrentPerform(iterations: shardCount) { shard in
                    let start = shard * blocksPerShard * 64
                    let end = min(count, (shard + 1) * blocksPerShard * 64)
                    guard start < end else { return }
                    let local = shortlistSign1Range(start: start, end: end, query: query)
                    buckets.withLock { $0[shard] = local }
                }
                var merged: [(slot: Int, score: Float)] = []
                merged.reserveCapacity(shardCount * query.limit)
                buckets.withLock { all in
                    for shard in all { merged.append(contentsOf: shard) }
                }
                merged.sort { a, b in
                    a.score != b.score ? a.score > b.score : externalIDs[a.slot] < externalIDs[b.slot]
                }
                if merged.count > query.limit { merged.removeLast(merged.count - query.limit) }
                return merged.map(\.slot)
            }
        #endif
        return shortlistSign1Range(start: 0, end: count, query: query).map(\.slot)
    }

    private func shortlistSign1Range(
        start: Int,
        end: Int,
        query: SignScanQuery
    ) -> [(slot: Int, score: Float)] {
        let tileRows = 4_096
        let limit = query.limit
        var tile = [UInt32](repeating: 0, count: min(tileRows, end - start))
        var best: [(slot: Int, score: Float)] = []
        best.reserveCapacity(limit * 2)
        var threshold = -Float.infinity
        let isCentered = centroid != nil

        var cursor = start
        while cursor < end {
            let n = min(tileRows, end - cursor)
            scanSign1Slice(
                planes: query.planes,
                start: cursor,
                rowCount: n,
                mask: query.mask,
                into: &tile,
                backend: query.backend
            )
            for local in 0 ..< n {
                let v = cursor + local
                if let mask = query.mask, ((mask[v >> 6] >> UInt64(v & 63)) & 1) == 0 { continue }
                let dotOne = query.qMin * Float(signPopcounts[v]) + query.delta * Float(tile[local])
                var est = (2.0 * dotOne - query.qBarLinearSum) * query.qScale * vectorScales[v]
                if isCentered { est += dotCentroid[v] + query.qShift }
                if best.count < limit || est > threshold
                    || (est == threshold && externalIDs[v] < externalIDs[best[limit - 1].slot])
                {
                    best.append((v, est))
                    if best.count >= limit * 2 {
                        best.sort { a, b in
                            a.score != b.score ? a.score > b.score : externalIDs[a.slot] < externalIDs[b.slot]
                        }
                        best.removeLast(best.count - limit)
                        threshold = best[limit - 1].score
                    }
                }
            }
            cursor += n
        }
        best.sort { a, b in
            a.score != b.score ? a.score > b.score : externalIDs[a.slot] < externalIDs[b.slot]
        }
        if best.count > limit { best.removeLast(best.count - limit) }
        return best
    }

    private func buildQueryBitPlanes4(qRot: [Float], invNorm: Float) -> QueryBitPlanes4 {
        var qMin = Float.infinity
        var qMax = -Float.infinity
        var scaled = [Float](repeating: 0, count: dimension)
        for i in 0 ..< dimension {
            let v = qRot[i] * invNorm
            scaled[i] = v
            qMin = min(qMin, v)
            qMax = max(qMax, v)
        }
        let delta = max((qMax - qMin) / 15.0, 1e-12)
        let invDelta = 1.0 / delta
        var planes = [UInt8](repeating: 0, count: 4 * signByteWidth)
        var qSum: Float = 0
        for i in 0 ..< dimension {
            let q = max(0, min(15, Int(((scaled[i] - qMin) * invDelta).rounded())))
            qSum += Float(q)
            let byteIdx = i >> 3
            let bit = UInt8(1 << (i & 7))
            if (q & 1) != 0 { planes[0 * signByteWidth + byteIdx] |= bit }
            if (q & 2) != 0 { planes[1 * signByteWidth + byteIdx] |= bit }
            if (q & 4) != 0 { planes[2 * signByteWidth + byteIdx] |= bit }
            if (q & 8) != 0 { planes[3 * signByteWidth + byteIdx] |= bit }
        }
        return QueryBitPlanes4(planes: planes, qMin: qMin, delta: delta, qSum: qSum)
    }

    private func selectTopSlots(scores: [Float], limit: Int) -> [(slot: Int, score: Float)] {
        guard limit > 0 else { return [] }
        let cap = min(limit, scores.count)
        var best: [(slot: Int, score: Float)] = []
        best.reserveCapacity(cap * 2)
        var threshold = -Float.infinity
        for v in 0 ..< scores.count {
            let s = scores[v]
            guard s.isFinite else { continue }
            if best.count < cap || s > threshold
                || (s == threshold && externalIDs[v] < externalIDs[best[cap - 1].slot])
            {
                best.append((v, s))
                if best.count >= cap * 2 {
                    best.sort { a, b in
                        a.score != b.score ? a.score > b.score : externalIDs[a.slot] < externalIDs[b.slot]
                    }
                    best.removeLast(best.count - cap)
                    threshold = best[cap - 1].score
                }
            }
        }
        best.sort { a, b in
            a.score != b.score ? a.score > b.score : externalIDs[a.slot] < externalIDs[b.slot]
        }
        if best.count > cap { best.removeLast(best.count - cap) }
        return best
    }

    @inline(__always)
    private func slotAllowed(_ slot: Int, mask: [UInt64]?) -> Bool {
        guard let mask else { return true }
        return ((mask[slot >> 6] >> UInt64(slot & 63)) & 1) != 0
    }
}
