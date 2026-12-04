"""Parity of the enrichment builders with the thesis datasets in `srgnn_datasets.py`.

Remove this module together with `srgnn_datasets.py`.
"""

from itertools import pairwise

import numpy as np
import pytest
import torch

from session_recommendation.enrichment.cluster_distance import ClusterDistanceAdjacency
from session_recommendation.enrichment.item_distance import ItemDistanceAdjacency
from session_recommendation.enrichment.normalization import AdjacencyNormalization
from session_recommendation.knowledge.item_clusters import ItemClusterKnowledge, KnowledgeMetadata
from session_recommendation.session_graph.adjacency import AdjacencyBuilder
from session_recommendation.srgnn_datasets import Augment_Matrix_Dataset, Clusters_Matrix_Dataset

SESSIONS = [[1, 2, 3, 2, 3], [4, 4, 5, 1], [6], [3, 6, 4, 2, 6]]
# The thesis batch truncates at the column with the fewest clicks, which cuts the last
# click of the longest sessions unless some column is all padding. A longer session
# that is never queried keeps one such column in every batch.
UNQUERIED_LONGER_SESSION = [1, 2, 3, 4, 5, 6]
ITEM_LABELS = np.asarray([0, 0, 1, 1, 2, 0, 2], dtype=np.int64)
CLUSTER_CENTERS = np.asarray([[0.0, 0.0], [1.0, 0.5], [-2.0, 1.0]])
ITEM_EMBEDDINGS = np.random.default_rng(0).normal(size=(len(ITEM_LABELS), 3)).astype(np.float32)
SEED = 13

NORMALIZATIONS = [
    pytest.param(AdjacencyNormalization.RAW, None, id="raw"),
    pytest.param(AdjacencyNormalization.DEGREE, None, id="degree"),
    pytest.param(AdjacencyNormalization.CLIPPED_TOTAL, 0.6, id="clipped_total"),
]


THESIS_DATA = ([*SESSIONS, UNQUERIED_LONGER_SESSION], [1] * (len(SESSIONS) + 1))


def _thesis_adjacency_blocks(dataset: Clusters_Matrix_Dataset | Augment_Matrix_Dataset) -> np.ndarray:
    _, adjacency_blocks, _, _, _ = dataset[list(range(len(SESSIONS)))]
    return adjacency_blocks


def _enrichment_adjacency_blocks(builder: AdjacencyBuilder, padded_node_count: int) -> np.ndarray:
    blocks = []
    for session in SESSIONS:
        nodes = np.unique(np.asarray([0, *session], dtype=np.int64))
        local_index = {int(item): index for index, item in enumerate(nodes)}
        transitions = [(local_index[source], local_index[target]) for source, target in pairwise(session)]
        incoming, outgoing = builder.build(nodes, transitions)
        block = np.zeros((padded_node_count, 2 * padded_node_count))
        block[: len(nodes), : len(nodes)] = incoming
        block[: len(nodes), padded_node_count : padded_node_count + len(nodes)] = outgoing
        blocks.append(block)
    return np.asarray(blocks)


@pytest.mark.filterwarnings("ignore:divide by zero encountered in divide:RuntimeWarning")
@pytest.mark.parametrize("augmentation_probability", [1.0, 0.5])
@pytest.mark.parametrize(("normalization", "clip_threshold"), NORMALIZATIONS)
def test_cluster_distance_matches_thesis_clusters_dataset(
    normalization: AdjacencyNormalization, clip_threshold: float | None, augmentation_probability: float
) -> None:
    # Arrange
    thesis_dataset = Clusters_Matrix_Dataset(
        ITEM_LABELS,
        CLUSTER_CENTERS,
        clip=clip_threshold or 0,  # pyright: ignore[reportArgumentType] -- the thesis infers int from clip=0 but its parser passes a float
        normalize=normalization is AdjacencyNormalization.DEGREE,
        p=augmentation_probability,
        noise_std=0.0,
        data=THESIS_DATA,
        rng=np.random.default_rng(SEED),
    )
    knowledge = ItemClusterKnowledge(
        item_labels=ITEM_LABELS,
        cluster_centers=CLUSTER_CENTERS,
        metadata=KnowledgeMetadata(algorithm="test", dataset="toy", hidden_size=2, source_run_id="run-1"),
    )
    builder = ClusterDistanceAdjacency(
        knowledge,
        augmentation_probability=augmentation_probability,
        normalization=normalization,
        prenormalized_distances=False,
        rng=np.random.default_rng(SEED),
        clip_threshold=clip_threshold,
    )

    # Act
    thesis_blocks = _thesis_adjacency_blocks(thesis_dataset)
    enrichment_blocks = _enrichment_adjacency_blocks(builder, padded_node_count=thesis_blocks.shape[1])

    # Assert
    np.testing.assert_allclose(enrichment_blocks, thesis_blocks, rtol=1e-6)


@pytest.mark.parametrize("augmentation_probability", [1.0, 0.5])
@pytest.mark.parametrize(("normalization", "clip_threshold"), NORMALIZATIONS)
def test_item_distance_matches_thesis_augment_matrix_dataset(
    normalization: AdjacencyNormalization, clip_threshold: float | None, augmentation_probability: float
) -> None:
    # Arrange
    embedding_module = torch.nn.Embedding.from_pretrained(torch.from_numpy(ITEM_EMBEDDINGS))
    thesis_dataset = Augment_Matrix_Dataset(
        embedding_module,
        clip=clip_threshold or 0,  # pyright: ignore[reportArgumentType] -- the thesis infers int from clip=0 but its parser passes a float
        normalize=normalization is AdjacencyNormalization.DEGREE,
        p=augmentation_probability,
        noise_std=0.0,
        data=THESIS_DATA,
        rng=np.random.default_rng(SEED),
    )
    builder = ItemDistanceAdjacency(
        ITEM_EMBEDDINGS,
        augmentation_probability=augmentation_probability,
        normalization=normalization,
        rng=np.random.default_rng(SEED),
        clip_threshold=clip_threshold,
    )

    # Act
    thesis_blocks = _thesis_adjacency_blocks(thesis_dataset)
    enrichment_blocks = _enrichment_adjacency_blocks(builder, padded_node_count=thesis_blocks.shape[1])

    # Assert
    np.testing.assert_allclose(enrichment_blocks, thesis_blocks, rtol=1e-6)
