import logging
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.mixture import GaussianMixture

from session_recommendation.knowledge.item_clusters import ItemClusterKnowledge, KnowledgeMetadata
from session_recommendation.knowledge.knowledge_source import KnowledgeSource

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class GaussianMixtureConfig:
    cluster_count: int = 16
    n_init: int = 2
    init_params: str = "k-means++"
    covariance_type: str = "full"
    tol: float = 1e-3


def cluster_with_gmm(
    item_embeddings: NDArray[np.floating],
    config: GaussianMixtureConfig,
    source: KnowledgeSource,
    rng: np.random.Generator,
) -> ItemClusterKnowledge:
    gaussian_mixture = GaussianMixture(
        n_components=config.cluster_count,
        n_init=config.n_init,
        init_params=config.init_params,  # pyright: ignore[reportArgumentType]
        weights_init=np.full(config.cluster_count, 1 / config.cluster_count),
        covariance_type=config.covariance_type,  # pyright: ignore[reportArgumentType]
        tol=config.tol,
        random_state=int(rng.integers(2**31 - 1)),
    )
    item_labels = gaussian_mixture.fit_predict(item_embeddings).astype(np.int64)
    logger.info("Fitted gaussian mixture with %d clusters", config.cluster_count)
    return ItemClusterKnowledge(
        item_labels=item_labels,
        cluster_centers=np.asarray(gaussian_mixture.means_, dtype=np.float64),
        metadata=KnowledgeMetadata(
            algorithm="gaussian_mixture",
            dataset=source.dataset,
            hidden_size=source.hidden_size,
            source_run_id=source.source_run_id,
            parameters={
                "cluster_count": config.cluster_count,
                "n_init": config.n_init,
                "init_params": config.init_params,
                "covariance_type": config.covariance_type,
                "tol": config.tol,
            },
        ),
        gaussian_mixture=gaussian_mixture,
    )
