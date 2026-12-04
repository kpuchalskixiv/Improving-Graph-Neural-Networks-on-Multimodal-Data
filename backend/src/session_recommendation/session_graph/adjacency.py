from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class AdjacencyBuilder(Protocol):
    """Turns one session into its weighted adjacency matrices.

    `nodes` holds the distinct item ids of the padded session in ascending
    order, so `nodes[0]` is the padding item 0 and local index 0 never takes
    part in a real edge. `transitions` holds one `(source, target)` pair of
    local node indices per consecutive pair of real clicks, in click order,
    repeats and self-loops included.

    Returns `(incoming, outgoing)`, both float [n, n] with n = len(nodes):
    `incoming[i, j]` is the weight node i gives to the edge j -> i, and
    `outgoing[i, j]` the weight node i gives to the edge i -> j. The SR-GNN
    gated graph cell multiplies hidden states by `incoming` and `outgoing`
    in that orientation. In the thesis code these are the transposes of the
    `u_A_in` and `u_A_out` matrices in `srgnn_datasets.py`.
    """

    def build(
        self, nodes: NDArray[np.int64], transitions: Sequence[tuple[int, int]]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
