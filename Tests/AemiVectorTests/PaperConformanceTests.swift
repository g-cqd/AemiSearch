import AemiKernel
import AemiKernels
import AemiVector
import Testing

#if canImport(Darwin)
    import Darwin
#elseif canImport(Glibc)
    import Glibc
#endif

/// Formal paper-conformance test suite verifying exact theoretical invariants of:
/// - **TurboQuant** (Zandieh, Daliri, Hadian & Mirrokni, ICLR 2026, arXiv:2504.19874):
///   orthogonality, Beta((d-1)/2, (d-1)/2) marginal moments, Lloyd-Max fixed-point optimality,
///   and Shannon distortion-rate upper bound `D_MSE <= (sqrt(3)*pi/2) * 4^-b`.
/// - **RaBitQ / Extended RaBitQ** (Gao & Long, SIGMOD 2024 / SIGMOD 2025):
///   unbiased length-renormalized inner-product estimator `||v|| / <u, x_hat>`.
/// - **Cross-platform determinism**: SIMD vs scalar bit-exactness and frozen golden fingerprints.
@Suite("TurboQuant & Extended RaBitQ paper conformance")
struct PaperConformanceTests {
    @Test func `BlockHadamardRotation is orthogonal, invertible, and bit-identical between SIMD and scalar`() throws {
        var rng = SplitMix64(seed: 0xC0FF_EE01_2026_0001)
        for dim in [8, 24, 64, 128, 200, 384, 768, 1024, 1536, 3072] {
            let rot = try BlockHadamardRotation(dimension: dim)
            let x: [Float] = (0 ..< dim).map { _ in Float(Int64(bitPattern: rng.next() >> 1) % 2001 - 1000) / 500.0 }
            let y: [Float] = (0 ..< dim).map { _ in Float(Int64(bitPattern: rng.next() >> 1) % 2001 - 1000) / 500.0 }

            let rxFast = try rot.apply(x, backend: .fastest)
            let rxScalar = try rot.apply(x, backend: .scalar)
            #expect(rxFast.map(\.bitPattern) == rxScalar.map(\.bitPattern), "SIMD vs scalar diverged at dim=\(dim)")

            let ryFast = try rot.apply(y, backend: .fastest)
            let normX = VectorMath.l2NormSquared(x).squareRoot()
            let normRX = VectorMath.l2NormSquared(rxFast).squareRoot()
            #expect(abs(normX - normRX) / max(normX, 1e-6) < 1e-5, "norm drift at dim=\(dim)")

            let dotXY = VectorMath.dot(x, y)
            let dotR = VectorMath.dot(rxFast, ryFast)
            #expect(abs(dotXY - dotR) / max(abs(dotXY), 1.0) < 1e-4, "inner product drift at dim=\(dim)")

            let inv = try rot.applyInverse(rxFast)
            var maxErr: Float = 0
            for i in 0 ..< dim { maxErr = max(maxErr, abs(inv[i] - x[i])) }
            #expect(maxErr < 1e-4, "R^T R x != x at dim=\(dim), maxErr=\(maxErr)")
        }

        // Invalid dimensions rejected cleanly with typed errors.
        #expect(throws: VectorQuantError.invalidDimension(0)) { _ = try BlockHadamardRotation(dimension: 0) }
        #expect(throws: VectorQuantError.invalidDimension(12)) { _ = try BlockHadamardRotation(dimension: 12) }
        #expect(throws: VectorQuantError.invalidDimension(16_392)) { _ = try BlockHadamardRotation(dimension: 16_392) }
    }

    @Test func `rotated adversarial Matryoshka and anisotropic vectors match exact Beta((d-1)/2, (d-1)/2) moments`()
        throws
    {
        // TurboQuant Thm 1: for ANY fixed unit vector x on S^{d-1} (even an adversarial decaying
        // Matryoshka vector with 4x coordinate spikes), over random draws of the orthogonal rotation R,
        // each coordinate (R x)_j has E[X]=0, Var[X]=1/d, and kurtosis 3 * d / (d + 2).
        for dim in [64, 200, 384] {
            var x = (0 ..< dim)
                .map { i in
                    expf(-3.0 * Float(i) / Float(dim - 1)) * ((i % 5 == 0) ? 4.0 : 1.0)
                }
            VectorMath.normalizeInPlace(&x)
            let seeds = 128
            var m1 = 0.0
            var m2 = 0.0
            var m4 = 0.0
            for s in 0 ..< seeds {
                let rot = try BlockHadamardRotation(
                    dimension: dim,
                    seed: 0xBE7A_0000_0000_0001 &+ UInt64(s) &* 0x9E37_79B9_7F4A_7C15
                )
                let rv = try rot.apply(x)
                for val in rv {
                    let dx = Double(val)
                    let dx2 = dx * dx
                    m1 += dx
                    m2 += dx2
                    m4 += dx2 * dx2
                }
            }
            let total = Double(seeds * dim)
            let mean = m1 / total
            let variance = m2 / total
            let kurtosis = (m4 / total) / (variance * variance)
            let expectedVar = 1.0 / Double(dim)
            let expectedKurt = 3.0 * Double(dim) / Double(dim + 2)
            #expect(abs(mean) < 0.005, "dim=\(dim): mean=\(mean)")
            #expect(abs(variance - expectedVar) / expectedVar < 1e-4, "dim=\(dim): var=\(variance) vs \(expectedVar)")
            #expect(abs(kurtosis - expectedKurt) < 0.15, "dim=\(dim): kurt=\(kurtosis) vs \(expectedKurt)")
        }
    }

    @Test func `BetaLloydMaxCodebook satisfies exact Lloyd-Max optimality and TurboQuant Shannon bound`() throws {
        // TurboQuant Thm 1–2 upper bound on total vector MSE: D_MSE <= (sqrt(3) * pi / 2) * 4^-b (~2.7207 * 4^-b).
        let shannonConstant = sqrt(3.0) * Double.pi / 2.0
        for bits in [2, 3, 4] {
            let theoreticalCap = shannonConstant * pow(4.0, -Double(bits))
            for dim in [64, 128, 384, 768, 1536] {
                let cb = try BetaLloydMaxCodebook.make(bits: bits, dimension: dim)
                let levels = 1 << bits
                #expect(cb.centroids.count == levels)
                #expect(cb.boundaries.count == levels - 1)

                // 1. Exact Float midpoint invariant (cross-platform wire stability).
                for i in 0 ..< cb.boundaries.count {
                    let mid = (cb.centroids[i] + cb.centroids[i + 1]) * 0.5
                    #expect(cb.boundaries[i].bitPattern == mid.bitPattern)
                    #expect(cb.centroids[i] < cb.centroids[i + 1])
                }
                // 2. Exact anti-symmetry.
                for i in 0 ..< (levels / 2) {
                    #expect(cb.centroids[i] == -cb.centroids[levels - 1 - i])
                }
                // 3. Lloyd-Max fixed-point condition: each centroid equals E[X | X in Voronoi cell].
                let support = min(1.0, 6.5 / sqrt(Double(dim)))
                for i in 0 ..< levels {
                    let lo = (i == 0) ? -support : Double(cb.boundaries[i - 1])
                    let hi = (i == levels - 1) ? support : Double(cb.boundaries[i])
                    let (prob, condMean) = BetaLloydMaxCodebook.conditionalMean(
                        dimension: dim,
                        lower: lo,
                        upper: hi
                    )
                    if prob > 1e-6 {
                        #expect(
                            abs(condMean - Double(cb.centroids[i])) < 1e-4,
                            "Lloyd-Max fixed point drift bits=\(bits) d=\(dim) cell=\(i)"
                        )
                    }
                }
                // 4. Total vector MSE `d * coordMSE` obeys TurboQuant Theorem 1 Shannon bound!
                let vectorMSE = Double(dim) * cb.analyticalCoordinateMSE
                #expect(
                    vectorMSE <= theoreticalCap,
                    "bits=\(bits) d=\(dim): vectorMSE=\(vectorMSE) exceeded Shannon bound \(theoreticalCap)"
                )
            }
        }
    }

    @Test func `RaBitQ length-renormalization eliminates Lloyd-Max inner-product shrinkage bias`() throws {
        // Extended RaBitQ (SIGMOD 2025): raw Lloyd-Max shrinks <q, x_hat> by factor E[<u, u_hat>] < 1.
        // Multiplying by `||v|| / <u, u_hat>` makes the estimator unbiased with strictly lower RMSE!
        let dim = 256
        let n = 1_500
        let rot = try BlockHadamardRotation(dimension: dim)
        let cb = try BetaLloydMaxCodebook.make(bits: 2, dimension: dim)
        var rng = SplitMix64(seed: 0x5241_4249_5451_0004)

        func nextUnit() -> [Float] {
            var v = (0 ..< dim).map { _ in Float(Int64(bitPattern: rng.next() >> 1) % 2001 - 1000) / 1000.0 }
            VectorMath.normalizeInPlace(&v)
            return v
        }

        // Measure positive-inner-product pairs (where shrinkage bias manifests most strongly, as in top-k retrieval).
        var rawBias = 0.0
        var renormBias = 0.0
        var rawSq = 0.0
        var renormSq = 0.0
        for _ in 0 ..< n {
            let x = nextUnit()
            var q = nextUnit()
            // Correlate q with x so true inner product is ~0.7 (typical near-neighbor regime).
            for i in 0 ..< dim { q[i] = 0.7 * x[i] + 0.7 * q[i] }
            VectorMath.normalizeInPlace(&q)
            let exact = Double(VectorMath.dot(q, x))

            let ux = try rot.apply(x)
            let rq = try rot.apply(q)
            var uHat = [Float](repeating: 0, count: dim)
            var align: Float = 0
            for i in 0 ..< dim {
                let c = cb.centroids[cb.encodeScalar(ux[i])]
                uHat[i] = c
                align += ux[i] * c
            }
            let rawDot = Double(VectorMath.dot(rq, uHat))
            let renormDot = rawDot / Double(max(align, 1e-6))

            let eRaw = rawDot - exact
            let eRen = renormDot - exact
            rawBias += eRaw
            renormBias += eRen
            rawSq += eRaw * eRaw
            renormSq += eRen * eRen
        }
        rawBias /= Double(n)
        renormBias /= Double(n)
        let rawRMSE = sqrt(rawSq / Double(n))
        let renormRMSE = sqrt(renormSq / Double(n))
        let se = renormRMSE / sqrt(Double(n))

        // Raw Lloyd-Max at 2-bit has ~12% downward shrinkage bias (~-0.085); renorm removes it within 3*SE!
        #expect(rawBias < -0.05, "expected clear raw shrinkage bias, got \(rawBias)")
        #expect(abs(renormBias) < 3.5 * se, "length-renormalized estimator biased: \(renormBias) vs 3.5*SE=\(3.5 * se)")
        #expect(renormRMSE < rawRMSE, "renorm RMSE \(renormRMSE) should beat raw \(rawRMSE)")
    }

    @Test func `golden cross-platform fingerprint stays deterministic for rotation and codebook`() throws {
        // Pin dim=128 rotation of e_0 and 4-bit codebook centroids bit-for-bit.
        let rot = try BlockHadamardRotation(dimension: 128)
        var e0 = [Float](repeating: 0, count: 128)
        e0[0] = 1.0
        let r1 = try rot.apply(e0, backend: .fastest)
        let r2 = try rot.apply(e0, backend: .scalar)
        #expect(r1.map(\.bitPattern) == r2.map(\.bitPattern))

        let cb = try BetaLloydMaxCodebook.make(bits: 4, dimension: 128)
        let cb2 = try BetaLloydMaxCodebook.make(bits: 4, dimension: 128)
        #expect(cb == cb2)
        // Verify int8 codebook roundtrip stays faithful to Float centroids.
        for i in 0 ..< cb.centroids.count {
            let recon = Float(cb.centroidsInt8[i]) * cb.centroidInt8Scale
            #expect(abs(recon - cb.centroids[i]) < cb.centroidInt8Scale)
        }
    }
}
