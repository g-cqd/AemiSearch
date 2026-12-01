/// Generic bounded min-heap keeping the `capacity` best elements according to `isBetter`,
/// with the worst retained element at index 0 for O(1) pruning-threshold reads.
internal struct TopKHeap<Element> {
    private var storage: [Element] = []
    private let capacity: Int
    private let isBetter: (Element, Element) -> Bool

    init(capacity: Int, isBetter: @escaping (Element, Element) -> Bool) {
        self.capacity = Swift.max(capacity, 0)
        self.isBetter = isBetter
        self.storage.reserveCapacity(self.capacity)
    }

    var count: Int { storage.count }

    /// The worst currently retained element (the pruning threshold once `count == capacity`).
    var worst: Element? { storage.first }

    mutating func insert(_ element: Element) {
        guard capacity > 0 else { return }
        if storage.count < capacity {
            storage.append(element)
            siftUp(from: storage.count - 1)
        } else if isBetter(element, storage[0]) {
            storage[0] = element
            siftDown(from: 0)
        }
    }

    func sortedElements() -> [Element] {
        storage.sorted(by: isBetter)
    }

    private mutating func siftUp(from index: Int) {
        var child = index
        while child > 0 {
            let parent = (child - 1) >> 1
            guard isBetter(storage[parent], storage[child]) else { break }
            storage.swapAt(parent, child)
            child = parent
        }
    }

    private mutating func siftDown(from index: Int) {
        var parent = index
        let n = storage.count
        while true {
            let left = (parent << 1) + 1
            let right = left + 1
            var worstIdx = parent
            if left < n, isBetter(storage[worstIdx], storage[left]) { worstIdx = left }
            if right < n, isBetter(storage[worstIdx], storage[right]) { worstIdx = right }
            if worstIdx == parent { break }
            storage.swapAt(parent, worstIdx)
            parent = worstIdx
        }
    }
}
