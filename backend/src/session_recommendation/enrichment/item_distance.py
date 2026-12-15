from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from session_recommendation.enrichment.normalization import (
    AdjacencyNormalization,
    normalize_transition_weights,
    require_consistent_clip_threshold,
)
from session_recommendation.enrichment.transition_weights import weigh_transitions
from session_recommendation.enrichment.validation import require_probability


class ItemDistanceAdjacency:
    """Weights session transitions by the inverse distance between item embeddings.

    `item_embeddings[item_id]` is the embedding of an item from a first
    training pass. With probability `augmentation_probability` a transition
    gets the inverse Euclidean distance between its items' embeddings, or
    becomes a loop edge when it repeats an item. Any other transition gets
    weight 1. `clip_threshold` is required by, and only allowed with,
    `AdjacencyNormalization.CLIPPED_TOTAL`.
    """

    def __init__(
        self,
        item_embeddings: NDArray[np.floating],
        *,
        augmentation_probability: float,
        normalization: AdjacencyNormalization,
        rng: np.random.Generator,
        clip_threshold: float | None = None,
    ) -> None:
        require_probability("augmentation_probability", augmentation_probability)
        require_consistent_clip_threshold(normalization, clip_threshold)
        self._item_embeddings = item_embeddings
        self._augmentation_probability = augmentation_probability
        self._normalization = normalization
        self._clip_threshold = clip_threshold
        self._rng = rng

    def build(
        self, nodes: NDArray[np.int64], transitions: Sequence[tuple[int, int]]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        embeddings = self._item_embeddings[nodes]
        transition_weights = weigh_transitions(
            len(nodes),
            transitions,
            self._augmentation_probability,
            self._rng,
            is_loop=lambda source, target: source == target,
            augmented_weight=lambda source, target: float(
                1.0 / np.linalg.norm(embeddings[source] - embeddings[target])
            ),
        )
        return normalize_transition_weights(transition_weights, self._normalization, self._clip_threshold)
