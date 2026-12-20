internal import Synchronization

#if canImport(Darwin)
    internal import Darwin
#elseif canImport(Glibc)
    internal import Glibc
#elseif canImport(Musl)
    internal import Musl
#endif

/// Optimal Lloyd-Max scalar quantization codebook for the exact finite-dimensional marginal
/// `Beta((d - 1)/2, (d - 1)/2)` shifted to `[-1, 1]` induced by random orthogonal rotation of
/// unit vectors on `S^{d-1}` (TurboQuant, Zandieh et al., ICLR 2026).
///
/// Cross-platform determinism: converged `Double` centroids are rounded to `Float` first, and
/// Voronoi decision boundaries are derived as exact `Float` midpoints `(c[i] + c[i + 1]) * 0.5`.
public struct BetaLloydMaxCodebook: Sendable, Equatable {
    private struct CacheKey: Hashable {
        let bits: Int
        let dimension: Int
    }

    private static let cache = Mutex<[CacheKey: BetaLloydMaxCodebook]>([:])

    /// Bit width per coordinate (`2`, `3`, or `4`).
    public let bits: Int
    /// Vector dimensionality `d` (`d >= 8`).
    public let dimension: Int
    /// Strictly ascending Voronoi decision boundaries (length `(1 << bits) - 1`).
    public let boundaries: [Float]
    /// Strictly ascending Lloyd-Max centroids (length `1 << bits`).
    public let centroids: [Float]
    /// Symmetric `Int8` quantized centroids (`[-127, 127]`) for ARMv8.6 `i8mm` `SMMLA` scoring.
    public let centroidsInt8: [Int8]
    /// Scale factor such that `Float(centroidsInt8[c]) * centroidInt8Scale ≈ centroids[c]`.
    public let centroidInt8Scale: Float
    /// Analytical per-coordinate mean-squared error `E[(X - Q(X))^2]` under `Beta((d-1)/2, (d-1)/2)`.
    public let analyticalCoordinateMSE: Double

    /// Returns the memoized exact Beta Lloyd-Max codebook for `(bits, dimension)`.
    public static func make(bits: Int, dimension: Int) throws(VectorQuantError) -> BetaLloydMaxCodebook {
        guard bits >= 2, bits <= 4 else { throw .unsupportedBitWidth(bits) }
        guard dimension >= 8, dimension <= BlockHadamardRotation.maxDimension else {
            throw .invalidDimension(dimension)
        }
        let key = CacheKey(bits: bits, dimension: dimension)
        if let hit = cache.withLock({ $0[key] }) {
            return hit
        }
        let built = solve(bits: bits, dimension: dimension)
        cache.withLock { $0[key] = built }
        return built
    }

    /// Quantizes one rotated unit-vector coordinate `x` into its nearest centroid index `0 ..< (1 << bits)`.
    @inline(__always)
    public func encodeScalar(_ x: Float) -> Int {
        var idx = 0
        for b in boundaries where x > b { idx += 1 }
        return idx
    }

    /// Evaluates the exact conditional mean `E[X | X in [lo, hi]]` under `Beta((d-1)/2, (d-1)/2)` on `[-1, 1]`.
    public static func conditionalMean(
        dimension: Int,
        lower lo: Double,
        upper hi: Double
    ) -> (probability: Double, mean: Double) {
        let a = (Double(dimension) - 1.0) / 2.0
        let logNorm = lgamma(2.0 * a) - 2.0 * lgamma(a) - (2.0 * a - 1.0) * log(2.0)
        // Composite Simpson's rule over 64 sub-intervals per Voronoi cell: smooth Beta integrand gives <1e-13 error.
        let steps = 64
        let h = (hi - lo) / Double(steps)
        var probSum = 0.0
        var momentSum = 0.0
        for s in 0 ... steps {
            let x = lo + h * Double(s)
            let w: Double = (s == 0 || s == steps) ? 1.0 : ((s & 1) == 1 ? 4.0 : 2.0)
            let oneMinusX2 = 1.0 - x * x
            let pdf: Double =
                oneMinusX2 > 1e-300 ? exp(logNorm + (a - 1.0) * log(oneMinusX2)) : 0.0
            probSum += w * pdf
            momentSum += w * x * pdf
        }
        let prob = probSum * (h / 3.0)
        let moment = momentSum * (h / 3.0)
        return (prob, prob > 1e-18 ? (moment / prob) : 0.5 * (lo + hi))
    }

    private static func solve(bits: Int, dimension: Int) -> BetaLloydMaxCodebook {
        let a = (Double(dimension) - 1.0) / 2.0
        let logNorm = lgamma(2.0 * a) - 2.0 * lgamma(a) - (2.0 * a - 1.0) * log(2.0)
        let std = 1.0 / sqrt(Double(dimension))
        let support = min(1.0, 6.5 * std)
        let levels = 1 << bits

        var c = (0 ..< levels)
            .map { i in
                let frac = Double(i) / Double(levels - 1)
                return (-2.5 + 5.0 * frac) * std
            }

        for _ in 0 ..< 160 {
            var edges = [Double](repeating: 0, count: levels + 1)
            edges[0] = -support
            for i in 0 ..< (levels - 1) { edges[i + 1] = 0.5 * (c[i] + c[i + 1]) }
            edges[levels] = support

            var next = c
            var maxDelta = 0.0
            for i in 0 ..< levels {
                let (prob, mean) = intervalMoments(
                    lo: edges[i],
                    hi: edges[i + 1],
                    a: a,
                    logNorm: logNorm
                )
                if prob > 1e-16 {
                    next[i] = mean
                }
                let d = abs(next[i] - c[i])
                if d > maxDelta { maxDelta = d }
            }
            // Enforce exact anti-symmetry `c[i] == -c[levels - 1 - i]` to eliminate floating-point drift.
            for i in 0 ..< (levels / 2) {
                let sym = 0.5 * (next[levels - 1 - i] - next[i])
                next[i] = -sym
                next[levels - 1 - i] = sym
            }
            c = next
            if maxDelta < 1e-11 { break }
        }

        // Round centroids to Float FIRST, then compute exact Float midpoints (cross-platform invariant).
        let centroidsF32 = c.map { Float($0) }
        let boundariesF32 = (0 ..< (levels - 1)).map { (centroidsF32[$0] + centroidsF32[$0 + 1]) * 0.5 }

        // Compute exact analytical coordinate MSE E[(X - Q(X))^2] using the final Float codebook.
        var totalMSE = 0.0
        for i in 0 ..< levels {
            let lo = (i == 0) ? -support : Double(boundariesF32[i - 1])
            let hi = (i == levels - 1) ? support : Double(boundariesF32[i])
            totalMSE += intervalMSE(
                lo: lo,
                hi: hi,
                centroid: Double(centroidsF32[i]),
                a: a,
                logNorm: logNorm
            )
        }

        // Precompute symmetric int8 centroid table for ARMv8.6 SMMLA.
        let maxAbs = centroidsF32.map { abs($0) }.max() ?? 1.0
        let i8Scale = max(maxAbs / 127.0, 1e-12)
        let centsI8 = centroidsF32.map { val -> Int8 in
            let q = Int((val / i8Scale).rounded())
            return Int8(max(-127, min(127, q)))
        }

        return BetaLloydMaxCodebook(
            bits: bits,
            dimension: dimension,
            boundaries: boundariesF32,
            centroids: centroidsF32,
            centroidsInt8: centsI8,
            centroidInt8Scale: i8Scale,
            analyticalCoordinateMSE: totalMSE
        )
    }

    private static func intervalMoments(
        lo: Double,
        hi: Double,
        a: Double,
        logNorm: Double
    ) -> (probability: Double, mean: Double) {
        let steps = 48
        let h = (hi - lo) / Double(steps)
        var probSum = 0.0
        var momentSum = 0.0
        for s in 0 ... steps {
            let x = lo + h * Double(s)
            let w: Double = (s == 0 || s == steps) ? 1.0 : ((s & 1) == 1 ? 4.0 : 2.0)
            let omx2 = 1.0 - x * x
            let pdf: Double = omx2 > 1e-300 ? exp(logNorm + (a - 1.0) * log(omx2)) : 0.0
            probSum += w * pdf
            momentSum += w * x * pdf
        }
        let prob = probSum * (h / 3.0)
        let moment = momentSum * (h / 3.0)
        return (prob, prob > 1e-16 ? (moment / prob) : 0.5 * (lo + hi))
    }

    private static func intervalMSE(
        lo: Double,
        hi: Double,
        centroid: Double,
        a: Double,
        logNorm: Double
    ) -> Double {
        let steps = 48
        let h = (hi - lo) / Double(steps)
        var mseSum = 0.0
        for s in 0 ... steps {
            let x = lo + h * Double(s)
            let w: Double = (s == 0 || s == steps) ? 1.0 : ((s & 1) == 1 ? 4.0 : 2.0)
            let omx2 = 1.0 - x * x
            let pdf: Double = omx2 > 1e-300 ? exp(logNorm + (a - 1.0) * log(omx2)) : 0.0
            let diff = x - centroid
            mseSum += w * diff * diff * pdf
        }
        return mseSum * (h / 3.0)
    }
}
