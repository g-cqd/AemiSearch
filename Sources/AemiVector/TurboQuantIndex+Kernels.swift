internal import AemiKernels

extension TurboQuantIndex {
    func scanSign1Slice(
        planes: [UInt8],
        start: Int,
        rowCount: Int,
        mask: [UInt64]?,
        into rawDots: inout [UInt32],
        backend: AemiKernels.Backend
    ) {
        planes.withUnsafeBufferPointer { qp in
            signCorpus.withUnsafeBufferPointer { sp in
                rawDots.withUnsafeMutableBufferPointer { op in
                    let corpusPtr = unsafe sp.baseAddress! + start * signByteWidth
                    if let mask {
                        mask.withUnsafeBufferPointer { mp in
                            unsafe AemiKernels.turboQuantScanSign1(
                                queryPlanes: qp.baseAddress!,
                                signCorpus: corpusPtr,
                                geometry: (signByteWidth, rowCount),
                                mask: mp.baseAddress! + (start >> 6),
                                into: op.baseAddress!,
                                backend: backend
                            )
                        }
                    } else {
                        unsafe AemiKernels.turboQuantScanSign1(
                            queryPlanes: qp.baseAddress!,
                            signCorpus: corpusPtr,
                            geometry: (signByteWidth, rowCount),
                            mask: nil,
                            into: op.baseAddress!,
                            backend: backend
                        )
                    }
                }
            }
        }
    }

    func scanSign1(
        planes: [UInt8],
        mask: [UInt64]?,
        into rawDots: inout [UInt32],
        backend: AemiKernels.Backend
    ) {
        planes.withUnsafeBufferPointer { qp in
            signCorpus.withUnsafeBufferPointer { sp in
                rawDots.withUnsafeMutableBufferPointer { op in
                    if let mask {
                        mask.withUnsafeBufferPointer { mp in
                            unsafe AemiKernels.turboQuantScanSign1(
                                queryPlanes: qp.baseAddress!,
                                signCorpus: sp.baseAddress!,
                                geometry: (signByteWidth, count),
                                mask: mp.baseAddress!,
                                into: op.baseAddress!,
                                backend: backend
                            )
                        }
                    } else {
                        unsafe AemiKernels.turboQuantScanSign1(
                            queryPlanes: qp.baseAddress!,
                            signCorpus: sp.baseAddress!,
                            geometry: (signByteWidth, count),
                            mask: nil,
                            into: op.baseAddress!,
                            backend: backend
                        )
                    }
                }
            }
        }
    }

    func scoreAllSMMLA(
        qRot: [Float],
        mask: [UInt64]?,
        into scores: inout [Float],
        backend: AemiKernels.Backend
    ) {
        var maxAbs: Float = 0
        for x in qRot { maxAbs = max(maxAbs, abs(x)) }
        let qStep = max(maxAbs / 127.0, 1e-12)
        let invQ = 1.0 / qStep
        var qEven = [Int8](repeating: 0, count: groupCount)
        var qOdd = [Int8](repeating: 0, count: groupCount)
        for g in 0 ..< groupCount {
            qEven[g] = Int8(max(-127, min(127, Int((qRot[g * 2] * invQ).rounded()))))
            qOdd[g] = Int8(max(-127, min(127, Int((qRot[g * 2 + 1] * invQ).rounded()))))
        }
        let combinedScale = qStep * codebook.centroidInt8Scale
        blockedCodes.withUnsafeBufferPointer { bp in
            vectorScales.withUnsafeBufferPointer { vp in
                codebook.centroidsInt8.withUnsafeBufferPointer { cp in
                    qEven.withUnsafeBufferPointer { qep in
                        qOdd.withUnsafeBufferPointer { qop in
                            scores.withUnsafeMutableBufferPointer { op in
                                let query = unsafe AemiKernels.TurboQuantSMMLAQuery(
                                    centroidsInt8: cp.baseAddress!,
                                    queryEvenInt8: qep.baseAddress!,
                                    queryOddInt8: qop.baseAddress!,
                                    queryScale: combinedScale
                                )
                                if let mask {
                                    mask.withUnsafeBufferPointer { mp in
                                        let corpus = unsafe AemiKernels.TurboQuantCorpus(
                                            blockedCodes: bp.baseAddress!,
                                            vectorScales: vp.baseAddress!,
                                            groupCount: groupCount,
                                            vectorCount: count,
                                            mask: mp.baseAddress!
                                        )
                                        unsafe AemiKernels.turboQuantScoreU4SMMLA(
                                            corpus: corpus,
                                            query: query,
                                            into: op.baseAddress!,
                                            backend: backend
                                        )
                                    }
                                } else {
                                    let corpus = unsafe AemiKernels.TurboQuantCorpus(
                                        blockedCodes: bp.baseAddress!,
                                        vectorScales: vp.baseAddress!,
                                        groupCount: groupCount,
                                        vectorCount: count
                                    )
                                    unsafe AemiKernels.turboQuantScoreU4SMMLA(
                                        corpus: corpus,
                                        query: query,
                                        into: op.baseAddress!,
                                        backend: backend
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    func scorePairSMMLA(
        qRot0: [Float],
        qRot1: [Float],
        mask: [UInt64]?,
        out0: inout [Float],
        out1: inout [Float],
        backend: AemiKernels.Backend
    ) {
        let p0 = quantizeSMMLAQuery(qRot0)
        let p1 = quantizeSMMLAQuery(qRot1)
        blockedCodes.withUnsafeBufferPointer { bp in
            vectorScales.withUnsafeBufferPointer { vp in
                codebook.centroidsInt8.withUnsafeBufferPointer { cp in
                    p0.even.withUnsafeBufferPointer { e0 in
                        p0.odd.withUnsafeBufferPointer { o0 in
                            p1.even.withUnsafeBufferPointer { e1 in
                                p1.odd.withUnsafeBufferPointer { o1 in
                                    out0.withUnsafeMutableBufferPointer { dst0 in
                                        out1.withUnsafeMutableBufferPointer { dst1 in
                                            let q0 = unsafe AemiKernels.TurboQuantSMMLAQuery(
                                                centroidsInt8: cp.baseAddress!,
                                                queryEvenInt8: e0.baseAddress!,
                                                queryOddInt8: o0.baseAddress!,
                                                queryScale: p0.scale
                                            )
                                            let q1 = unsafe AemiKernels.TurboQuantSMMLAQuery(
                                                centroidsInt8: cp.baseAddress!,
                                                queryEvenInt8: e1.baseAddress!,
                                                queryOddInt8: o1.baseAddress!,
                                                queryScale: p1.scale
                                            )
                                            if let mask {
                                                mask.withUnsafeBufferPointer { mp in
                                                    let corpus = unsafe AemiKernels.TurboQuantCorpus(
                                                        blockedCodes: bp.baseAddress!,
                                                        vectorScales: vp.baseAddress!,
                                                        groupCount: groupCount,
                                                        vectorCount: count,
                                                        mask: mp.baseAddress!
                                                    )
                                                    unsafe AemiKernels.turboQuantScoreU4SMMLABatch2(
                                                        corpus: corpus,
                                                        query0: q0,
                                                        query1: q1,
                                                        out0: dst0.baseAddress!,
                                                        out1: dst1.baseAddress!,
                                                        backend: backend
                                                    )
                                                }
                                            } else {
                                                let corpus = unsafe AemiKernels.TurboQuantCorpus(
                                                    blockedCodes: bp.baseAddress!,
                                                    vectorScales: vp.baseAddress!,
                                                    groupCount: groupCount,
                                                    vectorCount: count
                                                )
                                                unsafe AemiKernels.turboQuantScoreU4SMMLABatch2(
                                                    corpus: corpus,
                                                    query0: q0,
                                                    query1: q1,
                                                    out0: dst0.baseAddress!,
                                                    out1: dst1.baseAddress!,
                                                    backend: backend
                                                )
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private func quantizeSMMLAQuery(_ qRot: [Float]) -> (even: [Int8], odd: [Int8], scale: Float) {
        var maxAbs: Float = 0
        for x in qRot { maxAbs = max(maxAbs, abs(x)) }
        let qStep = max(maxAbs / 127.0, 1e-12)
        let invQ = 1.0 / qStep
        var qEven = [Int8](repeating: 0, count: groupCount)
        var qOdd = [Int8](repeating: 0, count: groupCount)
        for g in 0 ..< groupCount {
            qEven[g] = Int8(max(-127, min(127, Int((qRot[g * 2] * invQ).rounded()))))
            qOdd[g] = Int8(max(-127, min(127, Int((qRot[g * 2 + 1] * invQ).rounded()))))
        }
        return (qEven, qOdd, qStep * codebook.centroidInt8Scale)
    }

    func scoreAllU4LUT(
        qRot: [Float],
        mask: [UInt64]?,
        into scores: inout [Float],
        backend: AemiKernels.Backend
    ) {
        let cents = codebook.centroids
        var rawF32 = [Float](repeating: 0, count: groupCount * 32)
        var minVal = Float.infinity
        var maxVal = -Float.infinity
        for g in 0 ..< groupCount {
            let qe = qRot[g * 2]
            let qo = qRot[g * 2 + 1]
            let base = g * 32
            for c in 0 ..< 16 {
                let ve = qe * cents[c]
                let vo = qo * cents[c]
                rawF32[base + c] = ve
                rawF32[base + 16 + c] = vo
                minVal = min(minVal, min(ve, vo))
                maxVal = max(maxVal, max(ve, vo))
            }
        }
        let span = max(maxVal - minVal, 1e-12)
        let lutScale = span / 127.0
        let invScale = 127.0 / span
        let luts = rawF32.map { UInt8(max(0, min(127, Int((($0 - minVal) * invScale).rounded())))) }
        let bias = minVal * Float(dimension)
        dispatchLUTScore(
            LUTScoreInput(luts: luts, scale: lutScale, bias: bias, is4Bit: true),
            mask: mask,
            into: &scores,
            backend: backend
        )
    }

    func scoreAllU2LUT(
        qRot: [Float],
        mask: [UInt64]?,
        into scores: inout [Float],
        backend: AemiKernels.Backend
    ) {
        let cents = codebook.centroids
        var rawF32 = [Float](repeating: 0, count: groupCount * 32)
        var minVal = Float.infinity
        var maxVal = -Float.infinity
        for g in 0 ..< groupCount {
            let q0 = qRot[g * 4 + 0]
            let q1 = qRot[g * 4 + 1]
            let q2 = qRot[g * 4 + 2]
            let q3 = qRot[g * 4 + 3]
            let base = g * 32
            for nib in 0 ..< 16 {
                let c0 = cents[nib & 3]
                let c1 = cents[(nib >> 2) & 3]
                let vLo = q0 * c0 + q1 * c1
                let vHi = q2 * c0 + q3 * c1
                rawF32[base + nib] = vLo
                rawF32[base + 16 + nib] = vHi
                minVal = min(minVal, min(vLo, vHi))
                maxVal = max(maxVal, max(vLo, vHi))
            }
        }
        let span = max(maxVal - minVal, 1e-12)
        let lutScale = span / 127.0
        let invScale = 127.0 / span
        let luts = rawF32.map { UInt8(max(0, min(127, Int((($0 - minVal) * invScale).rounded())))) }
        let bias = minVal * Float(groupCount * 2)
        dispatchLUTScore(
            LUTScoreInput(luts: luts, scale: lutScale, bias: bias, is4Bit: false),
            mask: mask,
            into: &scores,
            backend: backend
        )
    }

    func dispatchLUTScore(
        _ input: LUTScoreInput,
        mask: [UInt64]?,
        into scores: inout [Float],
        backend: AemiKernels.Backend
    ) {
        blockedCodes.withUnsafeBufferPointer { bp in
            vectorScales.withUnsafeBufferPointer { vp in
                input.luts.withUnsafeBufferPointer { lp in
                    scores.withUnsafeMutableBufferPointer { op in
                        let query = unsafe AemiKernels.TurboQuantLUTQuery(
                            luts: lp.baseAddress!,
                            scale: input.scale,
                            bias: input.bias
                        )
                        if let mask {
                            mask.withUnsafeBufferPointer { mp in
                                let corpus = unsafe AemiKernels.TurboQuantCorpus(
                                    blockedCodes: bp.baseAddress!,
                                    vectorScales: vp.baseAddress!,
                                    groupCount: groupCount,
                                    vectorCount: count,
                                    mask: mp.baseAddress!
                                )
                                unsafe invokeLUT(
                                    corpus: corpus,
                                    query: query,
                                    is4Bit: input.is4Bit,
                                    into: op.baseAddress!,
                                    backend: backend
                                )
                            }
                        } else {
                            let corpus = unsafe AemiKernels.TurboQuantCorpus(
                                blockedCodes: bp.baseAddress!,
                                vectorScales: vp.baseAddress!,
                                groupCount: groupCount,
                                vectorCount: count
                            )
                            unsafe invokeLUT(
                                corpus: corpus,
                                query: query,
                                is4Bit: input.is4Bit,
                                into: op.baseAddress!,
                                backend: backend
                            )
                        }
                    }
                }
            }
        }
    }

    @unsafe
    private func invokeLUT(
        corpus: borrowing AemiKernels.TurboQuantCorpus,
        query: borrowing AemiKernels.TurboQuantLUTQuery,
        is4Bit: Bool,
        into out: UnsafeMutablePointer<Float>,
        backend: AemiKernels.Backend
    ) {
        if is4Bit {
            unsafe AemiKernels.turboQuantScoreU4LUT(corpus: corpus, query: query, into: out, backend: backend)
        } else {
            unsafe AemiKernels.turboQuantScoreU2LUT(corpus: corpus, query: query, into: out, backend: backend)
        }
    }

    func rescoreSlots(_ slots: [Int], qRot: [Float], qShift: Float, topK: Int) -> [VectorSearchHit] {
        let cands = slots.map { UInt32($0) }
        var exact = [Float](repeating: -.infinity, count: cands.count)
        blockedCodes.withUnsafeBufferPointer { bp in
            vectorScales.withUnsafeBufferPointer { vp in
                qRot.withUnsafeBufferPointer { qp in
                    codebook.centroids.withUnsafeBufferPointer { cp in
                        cands.withUnsafeBufferPointer { ip in
                            exact.withUnsafeMutableBufferPointer { op in
                                let corpus = unsafe AemiKernels.TurboQuantCorpus(
                                    blockedCodes: bp.baseAddress!,
                                    vectorScales: vp.baseAddress!,
                                    groupCount: groupCount,
                                    vectorCount: count
                                )
                                let query = unsafe AemiKernels.TurboQuantRescoreQuery(
                                    rotatedQuery: qp.baseAddress!,
                                    centroids: cp.baseAddress!,
                                    bits: UInt32(bitWidth),
                                    isVM8: usesVM8Layout
                                )
                                unsafe AemiKernels.turboQuantRescoreFloat(
                                    corpus: corpus,
                                    query: query,
                                    candidates: ip.baseAddress!,
                                    candidateCount: cands.count,
                                    into: op.baseAddress!
                                )
                            }
                        }
                    }
                }
            }
        }
        let isCentered = centroid != nil
        var hits: [VectorSearchHit] = []
        hits.reserveCapacity(slots.count)
        for (i, slot) in slots.enumerated() where exact[i].isFinite {
            let s = isCentered ? (exact[i] + dotCentroid[slot] + qShift) : exact[i]
            hits.append(VectorSearchHit(id: externalIDs[slot], score: s))
        }
        hits.sort { a, b in a.score != b.score ? a.score > b.score : a.id < b.id }
        if hits.count > topK { hits.removeLast(hits.count - topK) }
        return hits
    }
}
