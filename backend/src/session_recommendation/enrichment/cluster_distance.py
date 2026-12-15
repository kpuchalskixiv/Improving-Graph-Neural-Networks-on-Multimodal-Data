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
from session_recommendation.knowledge.item_clusters import ItemClusterKnowledge


class ClusterDistanceAdjacency:
    """Weights session transitions by how close the clusters of their items are.

    With probability `augmentation_probability` a transition between items of
    two clusters gets the inverse distance between the cluster centers, or,
    with `prenormalized_distances`, that inverse distance divided by its
    source cluster's row sum and scaled so the largest entry is 1. A
    transition inside one cluster becomes a loop edge. Any other transition
    gets weight 1. `clip_threshold` is required by, and only allowed with,
    `AdjacencyNormalization.CLIPPED_TOTAL`.
    """

    def __init__(
        self,
        knowledge: ItemClusterKnowledge,
        *,
        augmentation_probability: float,
        normalization: AdjacencyNormalization,
        prenormalized_distances: bool,
        rng: np.random.Generator,
        clip_threshold: float | None = None,
    ) -> None:
        require_probability("augmentation_probability", augmentation_probability)
        require_consistent_clip_threshold(normalization, clip_threshold)
        inverse_distances = _inverse_center_distances(knowledge.cluster_centers)
        self._item_labels = knowledge.item_labels
        self._cluster_affinities = _prenormalized(inverse_distances) if prenormalized_distances else inverse_distances
        self._augmentation_probability = augmentation_probability
        self._normalization = normalization
        self._clip_threshold = clip_threshold
        self._rng = rng

    def build(
        self, nodes: NDArray[np.int64], transitions: Sequence[tuple[int, int]]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        labels = self._item_labels[nodes]
        transition_weights = weigh_transitions(
            len(nodes),
            transitions,
            self._augmentation_probability,
            self._rng,
            is_loop=lambda source, target: bool(labels[source] == labels[target]),
            augmented_weight=lambda source, target: float(self._cluster_affinities[labels[source], labels[target]]),
        )
        return normalize_transition_weights(transition_weights, self._normalization, self._clip_threshold)


def _inverse_center_distances(cluster_centers: NDArray[np.float64]) -> NDArray[np.float64]:
    distances = np.linalg.norm(cluster_centers[:, np.newaxis, :] - cluster_centers[np.newaxis, :, :], axis=-1)
    with np.errstate(divide="ignore"):
        return 1.0 / distances


def _prenormalized(inverse_distances: NDArray[np.float64]) -> NDArray[np.float64]:
    finite = np.where(np.isinf(inverse_distances), 0.0, inverse_distances)
    row_normalized = finite / finite.sum(axis=1, keepdims=True)
    return row_normalized / row_normalized.max()
