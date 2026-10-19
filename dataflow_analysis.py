from collections import deque
from graph import DirectedAdjList, transpose
from functools import reduce
from utils import trace
from typing import Callable


def analyze_dataflow[V, T](
    G: DirectedAdjList[V],
    transfer: Callable[[V, T], T],
    bottom: T,
    join: Callable[[T, T], T]
):
    trans_G = transpose(G)
    mapping = {v: bottom for v in G.vertices()}
    worklist = deque(G.vertices())
    while worklist:
        node = worklist.pop()
        input = reduce(
            join, [mapping[v] for v in trans_G.adjacent(node)], bottom
        )
        output = transfer(node, input)
        if output != mapping[node]:
            mapping[node] = output
            for v in G.adjacent(node):
                worklist.append(v)
