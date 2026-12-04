from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from sklearn.mixture import GaussianMixture


@dataclass(frozen=True, slots=True)
class KnowledgeMetadata:
    """Where a piece of extracted knowledge came from."""

    algorithm: str
    dataset: str
    hidden_size: int
    source_run_id: str
    parameters: Mapping[str, str | int | float | bool | None] = field(default_factory=dict)


@dataclass(frozen=True, slots=True, eq=False)
class ItemClusterKnowledge:
    """Clusters of items found in the embeddings of a first training pass.

    `item_labels[item_id]` is the cluster of that item (padding row included)
    and `cluster_centers[label]` the center of a cluster in embedding space.
    `gaussian_mixture` is the fitted model when the clusters come from one,
    which the legacy GM-GNN needs to label sessions.
    """

    item_labels: NDArray[np.int64]
    cluster_centers: NDArray[np.float64]
    metadata: KnowledgeMetadata
    gaussian_mixture: GaussianMixture | None = None

    @property
    def cluster_count(self) -> int:
        return len(self.cluster_centers)
