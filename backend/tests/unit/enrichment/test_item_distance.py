import numpy as np
import pytest

from session_recommendation.enrichment.item_distance import ItemDistanceAdjacency
from session_recommendation.enrichment.normalization import AdjacencyNormalization
from session_recommendation.session_graph.adjacency import AdjacencyBuilder

# Item 2 is 0.25 away from item 1 and item 3 is 0.5 away from item 2, so the session
# 1 -> 2 -> 2 -> 3 weights 1->2 with 4 and 2->3 with 2 and records 2->2 as a loop.
ITEM_EMBEDDINGS = np.asarray([[9.0, 9.0], [0.0, 0.0], [0.25, 0.0], [0.25, 0.5]])
NODES = np.asarray([0, 1, 2, 3], dtype=np.int64)
TRANSITIONS = [(1, 2), (2, 2), (2, 3)]


def _builder(
    normalization: AdjacencyNormalization,
    *,
    augmentation_probability: float = 1.0,
    clip_threshold: float | None = None,
    seed: int = 0,
) -> AdjacencyBuilder:
    return ItemDistanceAdjacency(
        ITEM_EMBEDDINGS,
        augmentation_probability=augmentation_probability,
        normalization=normalization,
        rng=np.random.default_rng(seed),
        clip_threshold=clip_threshold,
    )


def test_raw_loop_weight_is_twice_largest_weight_into_its_source() -> None:
    # Arrange
    builder = _builder(AdjacencyNormalization.RAW)
    expected_outgoing = np.asarray(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 4.0, 0.0],
            [0.0, 0.0, 8.0, 2.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )

    # Act
    incoming, outgoing = builder.build(NODES, TRANSITIONS)

    # Assert
    np.testing.assert_allclose(outgoing, expected_outgoing)
    np.testing.assert_allclose(incoming, expected_outgoing.T)


def test_degree_normalization_weights_loops_per_direction() -> None:
    # Arrange
    builder = _builder(AdjacencyNormalization.DEGREE)
    expected_outgoing = np.asarray(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 2 / 3, 1 / 3],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    expected_incoming = np.asarray(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 1 / 3, 2 / 3, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )

    # Act
    incoming, outgoing = builder.build(NODES, TRANSITIONS)

    # Assert
    np.testing.assert_allclose(outgoing, expected_outgoing)
    np.testing.assert_allclose(incoming, expected_incoming)


def test_clipped_total_normalization_sets_loops_to_threshold() -> None:
    # Arrange
    builder = _builder(AdjacencyNormalization.CLIPPED_TOTAL, clip_threshold=3.0)
    expected_outgoing = (
        np.asarray(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 3.0, 0.0],
                [0.0, 0.0, 3.0, 2.0],
                [0.0, 0.0, 0.0, 0.0],
            ]
        )
        / 8.0
    )

    # Act
    incoming, outgoing = builder.build(NODES, TRANSITIONS)

    # Assert
    np.testing.assert_allclose(outgoing, expected_outgoing)
    np.testing.assert_allclose(incoming, expected_outgoing.T)


def test_transition_without_augmentation_gets_unit_weight_even_on_loop() -> None:
    # Arrange
    builder = _builder(AdjacencyNormalization.RAW, augmentation_probability=0.0)
    expected_outgoing = np.asarray(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )

    # Act
    _, outgoing = builder.build(NODES, TRANSITIONS)

    # Assert
    np.testing.assert_allclose(outgoing, expected_outgoing)


def test_same_seed_gives_same_adjacency() -> None:
    # Arrange
    first = _builder(AdjacencyNormalization.DEGREE, augmentation_probability=0.5, seed=4)
    second = _builder(AdjacencyNormalization.DEGREE, augmentation_probability=0.5, seed=4)
    transitions = [*TRANSITIONS, (3, 1), (1, 2), (2, 3)]

    # Act
    first_incoming, first_outgoing = first.build(NODES, transitions)
    second_incoming, second_outgoing = second.build(NODES, transitions)

    # Assert
    np.testing.assert_array_equal(first_incoming, second_incoming)
    np.testing.assert_array_equal(first_outgoing, second_outgoing)


@pytest.mark.parametrize(
    ("normalization", "clip_threshold"),
    [
        (AdjacencyNormalization.CLIPPED_TOTAL, None),
        (AdjacencyNormalization.CLIPPED_TOTAL, 0.0),
        (AdjacencyNormalization.DEGREE, 1.0),
        (AdjacencyNormalization.RAW, 1.0),
    ],
)
def test_rejects_clip_threshold_inconsistent_with_normalization(
    normalization: AdjacencyNormalization, clip_threshold: float | None
) -> None:
    # Arrange / Act / Assert
    with pytest.raises(ValueError, match="clip_threshold"):
        _builder(normalization, clip_threshold=clip_threshold)
