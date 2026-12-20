internal import AemiKernels

#if canImport(Darwin)
    internal import Darwin
#elseif canImport(Glibc)
    internal import Glibc
#elseif canImport(Musl)
    internal import Musl
#endif

extension TurboQuantIndex {
    private static let snapshotMagic: UInt32 = 0x3151_5441  // "ATQ1" little-endian
    private static let snapshotVersion: UInt32 = 1
    private static let snapshotHeaderBytes = 32
    private static let snapshotFlagCentered: UInt32 = 1
    private static let snapshotFlagNoSignPlane: UInt32 = 2

    private struct SnapshotHeader {
        let dim: Int
        let bits: Int
        let count: Int
        let seed: UInt64
        let isCentered: Bool
        let hasSignPlane: Bool
        let groups: Int
        let signWidth: Int
        let blocks: Int
        let signBytes: Int
        let codeBytes: Int
    }

    /// Serializes the index into a portable, architecture-independent binary snapshot with a trailing
    /// CRC32C integrity checksum. `vm8` codes are converted back to sequential layout so snapshots
    /// load identically across arm64 (`i8mm` / non-`i8mm`) and x86-64.
    public func serialized() -> [UInt8] {
        let blocks = (count + Self.blockVectors - 1) / Self.blockVectors
        var seqCodes = blockedCodes
        if usesVM8Layout, blocks > 0 {
            seqCodes.withUnsafeMutableBufferPointer { ptr in
                guard let base = ptr.baseAddress else { return }
                unsafe AemiKernels.turboQuantVM8ToSeq(base, blockCount: blocks, groupCount: groupCount)
            }
        }
        let isCentered = centroid != nil
        let totalPayload =
            Self.snapshotHeaderBytes
            + (isCentered ? dimension * 4 : 0)
            + count * 8 + count * 4 + (isCentered ? count * 4 : 0)
            + signCorpus.count + seqCodes.count + 4

        var out: [UInt8] = []
        out.reserveCapacity(totalPayload)
        Self.appendUInt32(&out, Self.snapshotMagic)
        Self.appendUInt32(&out, Self.snapshotVersion)
        Self.appendUInt32(&out, UInt32(dimension))
        Self.appendUInt32(&out, UInt32(bitWidth))
        let flags: UInt32 =
            (isCentered ? Self.snapshotFlagCentered : 0) | (hasSignPlane ? 0 : Self.snapshotFlagNoSignPlane)
        Self.appendUInt32(&out, flags)
        Self.appendUInt32(&out, UInt32(count))
        Self.appendUInt64(&out, rotation.seed)
        if let c = centroid {
            for v in c { Self.appendUInt32(&out, v.bitPattern) }
        }
        for id in externalIDs { Self.appendUInt64(&out, id) }
        for s in vectorScales { Self.appendUInt32(&out, s.bitPattern) }
        if isCentered {
            for dc in dotCentroid { Self.appendUInt32(&out, dc.bitPattern) }
        }
        out.append(contentsOf: signCorpus)
        out.append(contentsOf: seqCodes)

        let crc = out.withUnsafeBufferPointer { buf -> UInt32 in
            guard let base = buf.baseAddress else { return 0 }
            return unsafe AemiKernels.crc32c(0, base, count: buf.count)
        }
        Self.appendUInt32(&out, crc)
        return out
    }

    /// Loads and validates a binary snapshot produced by ``serialized()``.
    /// Verifies magic, version, CRC32C checksum, and exact byte lengths before allocating buffers.
    public init(serialized bytes: [UInt8], preferSMMLA: Bool = true) throws(VectorQuantError) {
        let header = try Self.parseSnapshotHeader(bytes)
        var cursor = Self.snapshotHeaderBytes

        var loadedCentroid: [Float]?
        if header.isCentered {
            loadedCentroid = Self.readFloatArray(bytes, count: header.dim, cursor: &cursor)
        }
        try self.init(
            dimension: header.dim,
            bitWidth: header.bits,
            centroid: loadedCentroid,
            seed: header.seed,
            preferSMMLA: preferSMMLA,
            includeSignPlane: header.hasSignPlane
        )

        let n = header.count
        self.externalIDs = [UInt64](repeating: 0, count: n)
        self.idToSlot.reserveCapacity(n)
        var maxID: UInt64 = 0
        for i in 0 ..< n {
            let id = Self.readUInt64(bytes, at: cursor)
            cursor += 8
            guard idToSlot[id] == nil else { throw .duplicateID(id) }
            self.externalIDs[i] = id
            self.idToSlot[id] = i
            if id >= maxID { maxID = id &+ 1 }
        }
        self.nextAutoID = maxID
        self.vectorScales = Self.readFloatArray(bytes, count: n, cursor: &cursor)
        self.dotCentroid =
            header.isCentered
            ? Self.readFloatArray(bytes, count: n, cursor: &cursor)
            : [Float](repeating: 0, count: n)

        if header.hasSignPlane {
            self.signCorpus = Array(bytes[cursor ..< (cursor + header.signBytes)])
            cursor += header.signBytes
            self.signPopcounts = [UInt16](repeating: 0, count: n)
            if n > 0 {
                self.signCorpus.withUnsafeBufferPointer { sp in
                    self.signPopcounts.withUnsafeMutableBufferPointer { pp in
                        unsafe AemiKernels.rowPopcount(
                            corpus: sp.baseAddress!,
                            width: header.signWidth,
                            count: n,
                            into: pp.baseAddress!
                        )
                    }
                }
            }
        }

        var codes = Array(bytes[cursor ..< (cursor + header.codeBytes)])
        if self.usesVM8Layout, header.blocks > 0 {
            codes.withUnsafeMutableBufferPointer { cp in
                guard let base = cp.baseAddress else { return }
                unsafe AemiKernels.turboQuantSeqToVM8(base, blockCount: header.blocks, groupCount: header.groups)
            }
        }
        self.blockedCodes = codes
    }

    /// Crash-safe atomic write to `path` (`O_CREAT | O_EXCL | O_NOFOLLOW` temp file + `fsync` + `rename`).
    public func writeAtomically(toPath path: String) throws(VectorQuantError) {
        let data = serialized()
        let tmpPath = "\(path).tmp.\(getpid()).\(UInt64.random(in: 0 ... UInt64.max))"
        let fd = unsafe open(tmpPath, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0o600)
        guard fd >= 0 else { throw .corruptedSnapshot("failed to create temp file at \(tmpPath)") }
        var writtenOK = false
        defer {
            _ = close(fd)
            if !writtenOK { _ = unsafe unlink(tmpPath) }
        }
        let ok = data.withUnsafeBytes { raw -> Bool in
            guard let base = raw.baseAddress else { return true }
            var offset = 0
            while offset < raw.count {
                let n = unsafe write(fd, base.advanced(by: offset), raw.count - offset)
                if n < 0 {
                    if errno == EINTR { continue }
                    return false
                }
                offset += n
            }
            return true
        }
        guard ok, fsync(fd) == 0 else {
            throw .corruptedSnapshot("failed to write/fsync temp file")
        }
        guard unsafe rename(tmpPath, path) == 0 else {
            throw .corruptedSnapshot("atomic rename failed")
        }
        writtenOK = true
    }

    private static func parseSnapshotHeader(_ bytes: [UInt8]) throws(VectorQuantError) -> SnapshotHeader {
        guard bytes.count >= snapshotHeaderBytes + 4 else {
            throw .corruptedSnapshot("snapshot truncated below header + checksum")
        }
        let payloadCount = bytes.count - 4
        let storedCRC = readUInt32(bytes, at: payloadCount)
        let computedCRC = bytes.withUnsafeBufferPointer { buf -> UInt32 in
            guard let base = buf.baseAddress else { return 0 }
            return unsafe AemiKernels.crc32c(0, base, count: payloadCount)
        }
        guard storedCRC == computedCRC else { throw .corruptedSnapshot("CRC32C checksum mismatch") }

        let magic = readUInt32(bytes, at: 0)
        let version = readUInt32(bytes, at: 4)
        let dim = Int(readUInt32(bytes, at: 8))
        let bits = Int(readUInt32(bytes, at: 12))
        let flags = readUInt32(bytes, at: 16)
        let n = Int(readUInt32(bytes, at: 20))
        let seed = readUInt64(bytes, at: 24)

        guard magic == snapshotMagic else { throw .corruptedSnapshot("invalid magic") }
        guard version == snapshotVersion else { throw .corruptedSnapshot("unsupported version \(version)") }
        let knownFlags = snapshotFlagCentered | snapshotFlagNoSignPlane
        guard (flags & ~knownFlags) == 0 else { throw .corruptedSnapshot("unknown flags") }
        guard dim >= 8, dim <= BlockHadamardRotation.maxDimension, dim % 8 == 0 else {
            throw .invalidDimension(dim)
        }
        guard bits == 2 || bits == 4 else { throw .unsupportedBitWidth(bits) }

        let isCentered = (flags & snapshotFlagCentered) != 0
        let hasSignPlane = (flags & snapshotFlagNoSignPlane) == 0
        let groups = (bits == 4) ? (dim / 2) : (dim / 4)
        let signW = dim / 8
        let blocks = (n + blockVectors - 1) / blockVectors

        let (codeBytes, ov1) = blocks.multipliedReportingOverflow(by: groups * blockVectors)
        let (signBytes, ov2) = hasSignPlane ? n.multipliedReportingOverflow(by: signW) : (0, false)
        let (metaBytes, ov3) = n.multipliedReportingOverflow(by: 8 + 4 + (isCentered ? 4 : 0))
        let centroidBytes = isCentered ? dim * 4 : 0
        guard !ov1, !ov2, !ov3 else { throw .corruptedSnapshot("size overflow") }
        let expected = snapshotHeaderBytes + centroidBytes + metaBytes + signBytes + codeBytes
        guard expected == payloadCount else {
            throw .corruptedSnapshot("length mismatch: expected \(expected), got \(payloadCount)")
        }
        return SnapshotHeader(
            dim: dim,
            bits: bits,
            count: n,
            seed: seed,
            isCentered: isCentered,
            hasSignPlane: hasSignPlane,
            groups: groups,
            signWidth: signW,
            blocks: blocks,
            signBytes: signBytes,
            codeBytes: codeBytes
        )
    }

    private static func readFloatArray(_ bytes: [UInt8], count: Int, cursor: inout Int) -> [Float] {
        var out = [Float](repeating: 0, count: count)
        for i in 0 ..< count {
            out[i] = Float(bitPattern: readUInt32(bytes, at: cursor))
            cursor += 4
        }
        return out
    }

    private static func appendUInt32(_ buf: inout [UInt8], _ v: UInt32) {
        buf.append(UInt8(truncatingIfNeeded: v))
        buf.append(UInt8(truncatingIfNeeded: v >> 8))
        buf.append(UInt8(truncatingIfNeeded: v >> 16))
        buf.append(UInt8(truncatingIfNeeded: v >> 24))
    }

    private static func appendUInt64(_ buf: inout [UInt8], _ v: UInt64) {
        appendUInt32(&buf, UInt32(truncatingIfNeeded: v))
        appendUInt32(&buf, UInt32(truncatingIfNeeded: v >> 32))
    }

    private static func readUInt32(_ buf: [UInt8], at i: Int) -> UInt32 {
        UInt32(buf[i])
            | (UInt32(buf[i + 1]) << 8)
            | (UInt32(buf[i + 2]) << 16)
            | (UInt32(buf[i + 3]) << 24)
    }

    private static func readUInt64(_ buf: [UInt8], at i: Int) -> UInt64 {
        UInt64(readUInt32(buf, at: i)) | (UInt64(readUInt32(buf, at: i + 4)) << 32)
    }
}
