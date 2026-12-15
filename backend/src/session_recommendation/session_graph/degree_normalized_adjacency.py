from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class DegreeNormalizedAdjacency:
    """SR-GNN adjacency: repeated transitions collapse to one unit edge, then
    incoming edges are divided by the in-degree of their target and outgoing
    edges by the out-degree of their source. Zero degrees count as 1.
    """

    def build(
        self, nodes: NDArray[np.int64], transitions: Sequence[tuple[int, int]]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        edges = np.zeros((len(nodes), len(nodes)))
        for source, target in transitions:
            edges[source, target] = 1.0
        in_degree = edges.sum(axis=0)
        out_degree = edges.sum(axis=1)
        in_degree[in_degree == 0] = 1.0
        out_degree[out_degree == 0] = 1.0
        incoming = (edges / in_degree).T
        outgoing = edges / out_degree[:, None]
        return incoming, outgoing
