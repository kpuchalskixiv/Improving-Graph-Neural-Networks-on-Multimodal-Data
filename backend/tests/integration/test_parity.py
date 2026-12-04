"""Parity of the session-graph datasets with batches recorded from the thesis code.

`tests/fixtures/parity/` holds the thesis datasets' output on the first 50 prefix examples of the
sample dataset; its README says how it was produced.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from session_recommendation.data.sessions import SessionSplit
from session_recommendation.enrichment.cluster_distance import ClusterDistanceAdjacency
from session_recommendation.enrichment.item_distance import ItemDistanceAdjacency
from session_recommendation.enrichment.normalization import AdjacencyNormalization
from session_recommendation.knowledge.item_clusters import ItemClusterKnowledge, KnowledgeMetadata
from session_recommendation.session_graph.adjacency import AdjacencyBuilder
from session_recommendation.session_graph.degree_normalized_adjacency import DegreeNormalizedAdjacency
from session_recommendation.session_graph.session_graph_dataset import SessionGraphDataset

pytestmark = pytest.mark.integration

_FIXTURES = Path(__file__).parent.parent / "fixtures" / "parity"


@dataclass(frozen=True, slots=True)
class _Recorded:
    inputs: dict[str, np.ndarray]
    thesis: dict[str, np.ndarray]


def _load_fixtures() -> _Recorded:
    with np.load(_FIXTURES / "inputs.npz") as inputs, np.load(_FIXTURES / "thesis_batches.npz") as thesis:
        return _Recorded(dict(inputs), dict(thesis))


def _split(inputs: dict[str, np.ndarray]) -> SessionSplit:
    ends = np.cumsum(inputs["session_lengths"])
    sessions = np.split(inputs["clicks"], ends[:-1])
    return SessionSplit([session.tolist() for session in sessions], inputs["targets"].tolist())


def _cluster_distance(
    inputs: dict[str, np.ndarray], normalization: AdjacencyNormalization, clip_threshold: float | None
) -> AdjacencyBuilder:
    knowledge = ItemClusterKnowledge(
        item_labels=inputs["item_labels"],
        cluster_centers=inputs["cluster_centers"],
        metadata=KnowledgeMetadata(algorithm="synthetic", dataset="sample", hidden_size=8, source_run_id="fixture"),
    )
    return ClusterDistanceAdjacency(
        knowledge,
        augmentation_probability=1.0,
        normalization=normalization,
        prenormalized_distances=False,
        rng=np.random.default_rng(0),
        clip_threshold=clip_threshold,
    )


def _item_distance(
    inputs: dict[str, np.ndarray], normalization: AdjacencyNormalization, clip_threshold: float | None
) -> AdjacencyBuilder:
    return ItemDistanceAdjacency(
        inputs["item_embeddings"],
        augmentation_probability=1.0,
        normalization=normalization,
        rng=np.random.default_rng(0),
        clip_threshold=clip_threshold,
    )


_Factory = Callable[[dict[str, np.ndarray]], AdjacencyBuilder]

_RAW, _DEGREE, _CLIPPED = (
    AdjacencyNormalization.RAW,
    AdjacencyNormalization.DEGREE,
    AdjacencyNormalization.CLIPPED_TOTAL,
)


def _clip(inputs: dict[str, np.ndarray], normalization: AdjacencyNormalization) -> float | None:
    return float(inputs["clip_threshold"]) if normalization is _CLIPPED else None


_CASES: list[tuple[str, _Factory]] = [
    ("srgnn", lambda inputs: DegreeNormalizedAdjacency()),
    *(
        (f"cluster_{name}", lambda inputs, n=normalization: _cluster_distance(inputs, n, _clip(inputs, n)))
        for name, normalization in (("raw", _RAW), ("degree", _DEGREE), ("clipped", _CLIPPED))
    ),
    *(
        (f"item_{name}", lambda inputs, n=normalization: _item_distance(inputs, n, _clip(inputs, n)))
        for name, normalization in (("raw", _RAW), ("degree", _DEGREE), ("clipped", _CLIPPED))
    ),
]


@pytest.mark.parametrize(("name", "make_builder"), _CASES, ids=[name for name, _ in _CASES])
def test_batches_match_the_thesis_datasets(name: str, make_builder: _Factory) -> None:
    # Arrange
    recorded = _load_fixtures()
    dataset = SessionGraphDataset(_split(recorded.inputs), make_builder(recorded.inputs))
    boundaries = recorded.inputs["batch_boundaries"]

    for batch_index, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        prefix = f"{name}_batch{batch_index}"

        # Act
        batch = dataset[list(range(start, end))]

        # Assert
        np.testing.assert_array_equal(batch.items.numpy(), recorded.thesis[f"{prefix}_items"])
        np.testing.assert_array_equal(batch.alias_indices.numpy(), recorded.thesis[f"{prefix}_alias_indices"])
        np.testing.assert_array_equal(batch.mask.numpy(), recorded.thesis[f"{prefix}_mask"])
        np.testing.assert_array_equal(batch.targets.numpy(), recorded.thesis[f"{prefix}_targets"])
        np.testing.assert_allclose(
            batch.adjacency.numpy(), recorded.thesis[f"{prefix}_adjacency"], rtol=1e-6, atol=1e-7
        )
