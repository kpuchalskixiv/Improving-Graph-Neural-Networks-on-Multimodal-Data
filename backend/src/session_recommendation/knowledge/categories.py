import numpy as np
from numpy.typing import NDArray

from session_recommendation.knowledge.item_clusters import ItemClusterKnowledge, KnowledgeMetadata
from session_recommendation.knowledge.knowledge_source import KnowledgeSource


def cluster_by_category(
    item_embeddings: NDArray[np.floating],
    item_categories: NDArray[np.generic],
    source: KnowledgeSource,
) -> ItemClusterKnowledge:
    """Clusters items by their catalogue category.

    Row 0 of both arrays is the padding item. It is excluded from the centers
    and labeled 0, which is harmless because padding never takes part in an
    edge, but it means label 0 is also the first real category.
    Categories are relabeled 0..C-1 in sorted category order.
    """
    if len(item_embeddings) != len(item_categories):
        raise ValueError(
            f"item_embeddings has {len(item_embeddings)} rows but item_categories has {len(item_categories)}"
        )
    categories, category_labels = np.unique(item_categories[1:], return_inverse=True)
    item_labels = np.concatenate([[0], category_labels]).astype(np.int64)
    real_item_embeddings = item_embeddings[1:]
    cluster_centers = np.asarray(
        [real_item_embeddings[category_labels == label].mean(axis=0) for label in range(len(categories))],
        dtype=np.float64,
    )
    return ItemClusterKnowledge(
        item_labels=item_labels,
        cluster_centers=cluster_centers,
        metadata=KnowledgeMetadata(
            algorithm="categories",
            dataset=source.dataset,
            hidden_size=source.hidden_size,
            source_run_id=source.source_run_id,
            parameters={"cluster_count": len(categories)},
        ),
    )
