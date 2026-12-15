from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from session_recommendation.enrichment.validation import require_probability
from session_recommendation.session_graph.adjacency import AdjacencyBuilder


class NoisyAdjacency:
    """Adds sparse Gaussian noise to the matrices of another adjacency builder.

    Each entry outside local node 0's row and column independently receives,
    with probability `noise_probability`, a draw from N(`mean`, `std`), so the
    padding node never gains an edge. With `std == 0` the inner matrices are
    returned as they are and no randomness is drawn.
    """

    def __init__(
        self,
        inner: AdjacencyBuilder,
        *,
        noise_probability: float,
        mean: float,
        std: float,
        rng: np.random.Generator,
    ) -> None:
        require_probability("noise_probability", noise_probability)
        if std < 0:
            raise ValueError(f"std must not be negative, got {std}")
        self._inner = inner
        self._noise_probability = noise_probability
        self._mean = mean
        self._std = std
        self._rng = rng

    def build(
        self, nodes: NDArray[np.int64], transitions: Sequence[tuple[int, int]]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        incoming, outgoing = self._inner.build(nodes, transitions)
        if self._std == 0:
            return incoming, outgoing
        return self._with_noise(incoming), self._with_noise(outgoing)

    def _with_noise(self, matrix: NDArray[np.float64]) -> NDArray[np.float64]:
        shape = matrix.shape
        noise_mask = self._rng.random(size=shape) < self._noise_probability
        noise_mask[0, :] = False
        noise_mask[:, 0] = False
        return matrix + noise_mask * self._rng.normal(loc=self._mean, scale=self._std, size=shape)
