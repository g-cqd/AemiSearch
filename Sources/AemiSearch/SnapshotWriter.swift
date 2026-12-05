internal import AemiKernel

/// Writes a snapshot's numbers little-endian, and byte strings with their length first.
struct SnapshotWriter {
    var bytes: [UInt8] = []

    mutating func write(_ value: UInt32) {
        let start = bytes.count
        bytes.append(contentsOf: repeatElement(0, count: 4))
        bytes.withUnsafeMutableBytes { unsafe $0.storeLE32(value, at: start) }
    }

    mutating func write(_ value: UInt64) {
        let start = bytes.count
        bytes.append(contentsOf: repeatElement(0, count: 8))
        bytes.withUnsafeMutableBytes { unsafe $0.storeLE64(value, at: start) }
    }

    mutating func write(bytes more: some Collection<UInt8>) {
        write(UInt64(more.count))
        bytes.append(contentsOf: more)
    }

    mutating func write(_ text: String) { write(bytes: Array(text.utf8)) }
}
