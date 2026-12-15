import logging
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import KMeans

from session_recommendation.knowledge.item_clusters import ItemClusterKnowledge, KnowledgeMetadata
from session_recommendation.knowledge.knowledge_source import KnowledgeSource

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class KMeansConfig:
    cluster_count: int = 16
    n_init: int = 8
    init_params: str = "k-means++"


def cluster_with_kmeans(
    item_embeddings: NDArray[np.floating],
    config: KMeansConfig,
    source: KnowledgeSource,
    rng: np.random.Generator,
) -> ItemClusterKnowledge:
    kmeans = KMeans(
        n_clusters=config.cluster_count,
        n_init=config.n_init,  # pyright: ignore[reportArgumentType] sklearn stub types n_init as str
        init=config.init_params,
        random_state=int(rng.integers(2**31 - 1)),
    )
    item_labels = kmeans.fit_predict(item_embeddings).astype(np.int64)
    logger.info("Fitted k-means with %d clusters", config.cluster_count)
    return ItemClusterKnowledge(
        item_labels=item_labels,
        cluster_centers=np.asarray(kmeans.cluster_centers_, dtype=np.float64),
        metadata=KnowledgeMetadata(
            algorithm="kmeans",
            dataset=source.dataset,
            hidden_size=source.hidden_size,
            source_run_id=source.source_run_id,
            parameters={
                "cluster_count": config.cluster_count,
                "n_init": config.n_init,
                "init_params": config.init_params,
            },
        ),
    )
