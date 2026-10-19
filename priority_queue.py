from typing import Callable

type _Comparator[K] = Callable[[K, K], bool]
type _ComparatorWithPosition[K] = _Comparator[KeyWithPosition[K]]


class PriorityQueue[K]:
    def __init__(self, less: _ComparatorWithPosition[K]):
        self.heap = Heap([], less, update_position)
        self.get_key_and_pos = {}

    def __repr__(self):
        return repr(self.heap)

    def push(self, key: K):
        kp = KeyWithPosition(key)
        self.get_key_and_pos[key] = kp
        self.heap.insert(kp)

    def pop(self) -> K:
        return self.heap.extract_max().key

    def increase_key(self, key: K):
        obj = self.get_key_and_pos[key]
        heap_increase_key(self.heap, obj.position)

    def empty(self) -> bool:
        return self.heap.heap_size == 0


class KeyWithPosition[K]:
    def __init__(self, k: K):
        self.key = k
        self.position = -1

    def __repr__(self):
        return str(self.key) + '@' + repr(self.position)


def update_position[K](key_with_pos: KeyWithPosition[K], pos: int):
    key_with_pos.position = pos


class Heap[K]:
    def __init__(
        self,
        data: list[K],
        less: _Comparator[K],
        update: Callable[[K, int], None]
    ):
        self.data = data
        self.less = less
        self.update = update
        i = 0
        for obj in self.data:
            self.update(obj, i)
            i += 1
        build_max_heap(self)

    def __repr__(self) -> str:
        return repr(self.data[:self.heap_size])

    def maximum(self) -> K:
        return self.data[0]

    def insert(self, obj: K):
        self.heap_size += 1
        if len(self.data) < self.heap_size:
            self.data.append(obj)
        else:
            self.data[self.heap_size - 1] = obj
        self.update(obj, self.heap_size - 1)
        heap_increase_key(self, self.heap_size - 1)

    def extract_max(self) -> K:
        assert self.heap_size != 0
        max = self.data[0]
        self.data[0] = self.data[self.heap_size-1]
        self.update(self.data[0], 0)
        self.heap_size -= 1
        max_heapify(self, 0)
        return max


def left(i: int) -> int:
    return 2 * i + 1


def right(i: int) -> int:
    return 2 * (i + 1)


def parent(i: int) -> int:
    return (i - 1) // 2


def swap[K](A: list[K], i: int, j: int):
    A[i], A[j] = A[j], A[i]


def heap_increase_key[K](H: Heap[K], i: int):
    while i > 0 and H.less(H.data[parent(i)], H.data[i]):
        swap(H.data, i, parent(i))
        H.update(H.data[i], i)
        H.update(H.data[parent(i)], parent(i))
        i = parent(i)


def max_heapify[K](H: Heap[K], i: int):
    l = left(i)
    r = right(i)
    if l < H.heap_size and H.less(H.data[i], H.data[l]):
        largest = l
    else:
        largest = i
    if r < H.heap_size and H.less(H.data[largest], H.data[r]):
        largest = r
    if largest != i:
        swap(H.data, i, largest)
        H.update(H.data[i], i)
        H.update(H.data[largest], largest)
        max_heapify(H, largest)


def build_max_heap[K](H: Heap[K]):
    H.heap_size = len(H.data)
    last_parent = len(H.data) // 2
    for i in range(last_parent, -1, -1):
        max_heapify(H, i)


def heap_sort[K](H: Heap[K]):
    build_max_heap(H)
    for i in range(len(H.data)-1, 0, -1):
        swap(H.data, 0, i)
        H.update(H.data[0], 0)
        H.update(H.data[i], i)
        H.heap_size -= 1
        max_heapify(H, 0)


def ignore_update(_obj: object, _pos: int): pass


if __name__ == "__main__":
    # test Heap build and extract_max
    L = [4, 3, 5, 1, 2]
    h = Heap(L, lambda x, y: x < y, ignore_update)
    for i in range(5, 0, -1):
        assert h.extract_max() == i

    # test Heap insert
    L = [4, 3, 5, 1, 2]
    for k in L:
        h.insert(k)
    for i in range(5, 0, -1):
        assert h.extract_max() == i

    # test heap_sort
    L = [4, 3, 5, 1, 2]
    h = Heap(L, lambda x, y: x < y, ignore_update)
    heap_sort(h)
    for i in range(0, 5):
        assert L[i] == i + 1

    # test PriorityQeueue push and pop
    L = {'a': 4, 'b': 3, 'c': 5, 'd': 1, 'e': 2}

    def less(x, y):
        return L[x.key] < L[y.key]
    Q = PriorityQueue(less)
    for k, v in L.items():
        Q.push(k)
    P = ['c', 'a', 'b', 'e', 'd']
    for i in range(0, len(P)):
        assert Q.pop() == P[i]

    # test increase_key
    Q = PriorityQueue(less)
    for k, v in L.items():
        Q.push(k)
    for k, v in L.items():
        L[k] = v + 2
        Q.increase_key(k)
    for i in range(5, 0, -1):
        k = Q.pop()
        assert L[k] == i + 2

    print('passed all tests')
