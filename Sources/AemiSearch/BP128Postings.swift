/// SIMD-BP128-style bit-packed delta codec for 128-posting inverted-index blocks
/// (Daniel Lemire & Leonid Boytsov, Software: Practice & Experience 2015:
/// *Decoding Billions of Integers per Second Through Vectorization*).
///
/// Packs up to 128 monotonically increasing `UInt32` document IDs as `(firstDoc, bitWidth, packedDeltas)`
/// using the exact minimum bit-width `b in 0...32` required by the maximum delta in the block,
/// achieving **4×–8× smaller postings storage** than uncompressed 4-byte `UInt32` arrays while
/// supporting $O(1)$ block-skipping via stored block metadata.
public struct BP128Block: Sendable, Equatable {
    /// First document ID in the block (delta anchor).
    public let baseDoc: UInt32
    /// Number of document IDs encoded (`1...128`).
    public let count: UInt8
    /// Bit-width per delta (`0...32`).
    public let deltaBits: UInt8
    /// Maximum term frequency inside this block (for $O(1)$ Block-Max WAND/BMP upper bounds).
    public let maxTF: UInt32
    /// Packed delta words (`ceil((count - 1) * deltaBits / 64)` `UInt64` words).
    public let packedDeltas: [UInt64]

    /// Encodes a non-empty sorted slice of up to 128 `(docID, tf)` postings into a compact BP128 block.
    public init(docIDs: [UInt32], maxTF: UInt32 = 1) {
        precondition(!docIDs.isEmpty && docIDs.count <= 128)
        self.baseDoc = docIDs[0]
        self.count = UInt8(docIDs.count)
        self.maxTF = maxTF

        let deltaCount = docIDs.count - 1
        guard deltaCount > 0 else {
            self.deltaBits = 0
            self.packedDeltas = []
            return
        }

        // Compute max delta (subtracting 1 since docIDs are strictly increasing -> delta >= 1).
        var maxDeltaMinus1: UInt32 = 0
        for i in 1 ..< docIDs.count {
            let d = docIDs[i] &- docIDs[i - 1] &- 1
            if d > maxDeltaMinus1 { maxDeltaMinus1 = d }
        }
        let bits = maxDeltaMinus1 == 0 ? 0 : (32 - maxDeltaMinus1.leadingZeroBitCount)
        self.deltaBits = UInt8(bits)

        guard bits > 0 else {
            self.packedDeltas = []
            return
        }
        let totalBits = deltaCount * bits
        var words = [UInt64](repeating: 0, count: (totalBits + 63) >> 6)
        var bitPos = 0
        for i in 1 ..< docIDs.count {
            let val = UInt64(docIDs[i] &- docIDs[i - 1] &- 1)
            let wordIdx = bitPos >> 6
            let bitOff = bitPos & 63
            words[wordIdx] |= val &<< UInt64(bitOff)
            if bitOff + bits > 64 {
                words[wordIdx + 1] |= val &>> UInt64(64 - bitOff)
            }
            bitPos += bits
        }
        self.packedDeltas = words
    }

    /// Approximate serialized byte footprint of this block.
    public var byteSize: Int {
        10 + packedDeltas.count * 8
    }

    /// Unpacks all `count` document IDs into `out` (which must have capacity `>= Int(count)`),
    /// returning the number of document IDs written. Zero heap allocations.
    @discardableResult
    public func decode(into out: UnsafeMutablePointer<UInt32>) -> Int {
        let n = Int(count)
        guard n > 0 else { return 0 }
        var cur = baseDoc
        unsafe out[0] = cur
        let bits = Int(deltaBits)
        if bits == 0 {
            for i in 1 ..< n {
                cur &+= 1
                unsafe out[i] = cur
            }
            return n
        }
        let mask: UInt64 = bits == 64 ? ~0 : ((1 &<< UInt64(bits)) &- 1)
        var bitPos = 0
        packedDeltas.withUnsafeBufferPointer { buf in
            guard let wBase = buf.baseAddress else { return }
            for i in 1 ..< n {
                let wordIdx = bitPos >> 6
                let bitOff = bitPos & 63
                var val = (unsafe wBase[wordIdx] &>> UInt64(bitOff))
                if bitOff + bits > 64 {
                    val |= unsafe wBase[wordIdx + 1] &<< UInt64(64 - bitOff)
                }
                cur &+= UInt32(truncatingIfNeeded: val & mask) &+ 1
                unsafe out[i] = cur
                bitPos += bits
            }
        }
        return n
    }
}
