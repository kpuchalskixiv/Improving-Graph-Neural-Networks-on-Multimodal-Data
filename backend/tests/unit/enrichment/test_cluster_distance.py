import numpy as np
import pytest

from session_recommendation.enrichment.cluster_distance import ClusterDistanceAdjacency
from session_recommendation.enrichment.normalization import AdjacencyNormalization
from session_recommendation.knowledge.item_clusters import ItemClusterKnowledge, KnowledgeMetadata
from session_recommendation.session_graph.adjacency import AdjacencyBuilder

METADATA = KnowledgeMetadata(algorithm="test", dataset="toy", hidden_size=1, source_run_id="run-1")


def _knowledge(item_labels: list[int], cluster_centers: list[list[float]]) -> ItemClusterKnowledge:
    return ItemClusterKnowledge(
        item_labels=np.asarray(item_labels, dtype=np.int64),
        cluster_centers=np.asarray(cluster_centers, dtype=np.float64),
        metadata=METADATA,
    )


def _builder(
    knowledge: ItemClusterKnowledge,
    normalization: AdjacencyNormalization = AdjacencyNormalization.RAW,
    *,
    augmentation_probability: float = 1.0,
    prenormalized_distances: bool = False,
    clip_threshold: float | None = None,
    seed: int = 0,
) -> AdjacencyBuilder:
    return ClusterDistanceAdjacency(
        knowledge,
        augmentation_probability=augmentation_probability,
        normalization=normalization,
        prenormalized_distances=prenormalized_distances,
        rng=np.random.default_rng(seed),
        clip_threshold=clip_threshold,
    )


# Items 1, 2, 3 sit in clusters 0, 1, 2 with centers 0, 1 and -2 on a line, and the
# session 1 -> 2 -> 1 -> 3 gives edge weights 1/1 for 1->2 and 2->1 and 1/2 for 1->3.
THREE_ITEM_KNOWLEDGE = _knowledge([0, 0, 1, 2], [[0.0], [1.0], [-2.0]])
THREE_ITEM_NODES = np.asarray([0, 1, 2, 3], dtype=np.int64)
THREE_ITEM_TRANSITIONS = [(1, 2), (2, 1), (1, 3)]


def test_raw_weights_are_inverse_cluster_center_distances() -> None:
    # Arrange
    builder = _builder(THREE_ITEM_KNOWLEDGE, AdjacencyNormalization.RAW)
    expected_outgoing = np.asarray(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.5],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )

    # Act
    incoming, outgoing = builder.build(THREE_ITEM_NODES, THREE_ITEM_TRANSITIONS)

    # Assert
    np.testing.assert_allclose(outgoing, expected_outgoing)
    np.testing.assert_allclose(incoming, expected_outgoing.T)


def test_degree_normalization_makes_every_used_row_sum_to_one() -> None:
    # Arrange
    builder = _builder(THREE_ITEM_KNOWLEDGE, AdjacencyNormalization.DEGREE)
    expected_outgoing = np.asarray(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 2 / 3, 1 / 3],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    expected_incoming = np.asarray(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ]
    )

    # Act
    incoming, outgoing = builder.build(THREE_ITEM_NODES, THREE_ITEM_TRANSITIONS)

    # Assert
    np.testing.assert_allclose(outgoing, expected_outgoing)
    np.testing.assert_allclose(incoming, expected_incoming)


def test_clipped_total_normalization_clips_then_divides_by_total_weight() -> None:
    # Arrange
    builder = _builder(THREE_ITEM_KNOWLEDGE, AdjacencyNormalization.CLIPPED_TOTAL, clip_threshold=0.8)
    expected_outgoing = (
        np.asarray(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.8, 0.5],
                [0.0, 0.8, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ]
        )
        / 2.1
    )

    # Act
    incoming, outgoing = builder.build(THREE_ITEM_NODES, THREE_ITEM_TRANSITIONS)

    # Assert
    np.testing.assert_allclose(outgoing, expected_outgoing)
    np.testing.assert_allclose(incoming, expected_outgoing.T)


def test_same_cluster_transition_is_weighted_as_loop_from_source_column() -> None:
    # Arrange
    knowledge = _knowledge([0, 0, 0, 1], [[0.0], [0.25]])
    builder = _builder(knowledge, AdjacencyNormalization.RAW)
    nodes = np.asarray([0, 1, 2, 3], dtype=np.int64)

    # Act
    _, outgoing = builder.build(nodes, [(3, 1), (1, 2)])

    # Assert
    assert outgoing[3, 1] == pytest.approx(4.0)
    assert outgoing[1, 2] == pytest.approx(8.0)


def test_prenormalized_distances_are_looked_up_by_cluster_labels() -> None:
    # Arrange
    # Centers 0, 1, 3 give the prenormalized table
    # [[0, 1, 1/3], [8/9, 0, 4/9], [8/15, 4/5, 0]]. Item 1 is in cluster 2 and item 2
    # in cluster 0, so the edge between local nodes 1 and 2 reads entry [2, 0] = 8/15,
    # where indexing by local positions would read entry [1, 2] = 4/9.
    knowledge = _knowledge([0, 2, 0], [[0.0], [1.0], [3.0]])
    builder = _builder(knowledge, AdjacencyNormalization.RAW, prenormalized_distances=True)
    nodes = np.asarray([0, 1, 2], dtype=np.int64)

    # Act
    _, outgoing = builder.build(nodes, [(1, 2)])

    # Assert
    assert outgoing[1, 2] == pytest.approx(8 / 15)
    assert outgoing[1, 2] != pytest.approx(4 / 9)


@pytest.mark.parametrize(
    ("transition", "expected_weight"),
    [
        pytest.param((1, 2), 1.0, id="global-maximum-0-1"),
        pytest.param((1, 3), 1 / 3, id="row-0-to-2"),
        pytest.param((2, 1), 8 / 9, id="row-1-to-0"),
    ],
)
def test_prenormalized_table_is_row_normalized_then_scaled_by_its_maximum(
    transition: tuple[int, int], expected_weight: float
) -> None:
    # Arrange
    # Items 1, 2, 3 sit in clusters 0, 1, 2 with centers 0, 1, 3; the inverse distances
    # [[0, 1, 1/3], [1, 0, 1/2], [1/3, 1/2, 0]] normalized per row become
    # [[0, 3/4, 1/4], [2/3, 0, 1/3], [2/5, 3/5, 0]], and dividing by 3/4 gives the table.
    knowledge = _knowledge([0, 0, 1, 2], [[0.0], [1.0], [3.0]])
    builder = _builder(knowledge, AdjacencyNormalization.RAW, prenormalized_distances=True)
    nodes = np.asarray([0, 1, 2, 3], dtype=np.int64)
    source, target = transition

    # Act
    _, outgoing = builder.build(nodes, [transition])

    # Assert
    assert outgoing[source, target] == pytest.approx(expected_weight)


def test_transition_without_augmentation_gets_unit_weight() -> None:
    # Arrange
    builder = _builder(THREE_ITEM_KNOWLEDGE, AdjacencyNormalization.RAW, augmentation_probability=0.0)
    expected_outgoing = np.asarray(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )

    # Act
    _, outgoing = builder.build(THREE_ITEM_NODES, THREE_ITEM_TRANSITIONS)

    # Assert
    np.testing.assert_allclose(outgoing, expected_outgoing)


def test_later_transition_overwrites_weight_of_same_edge() -> None:
    # Arrange
    seed = 3
    first_draw, second_draw = np.random.default_rng(seed).random(2)
    assert first_draw < second_draw
    builder = _builder(
        THREE_ITEM_KNOWLEDGE,
        AdjacencyNormalization.RAW,
        augmentation_probability=(first_draw + second_draw) / 2,
        seed=seed,
    )

    # Act
    _, outgoing = builder.build(THREE_ITEM_NODES, [(1, 3), (1, 3)])

    # Assert
    assert outgoing[1, 3] == 1.0


def test_one_augmentation_draw_is_taken_per_transition() -> None:
    # Arrange
    generator = np.random.default_rng(5)
    reference = np.random.default_rng(5)
    builder = ClusterDistanceAdjacency(
        THREE_ITEM_KNOWLEDGE,
        augmentation_probability=0.5,
        normalization=AdjacencyNormalization.RAW,
        prenormalized_distances=False,
        rng=generator,
    )
    transitions = [(1, 2), (2, 2), (1, 2), (2, 1)]

    # Act
    builder.build(THREE_ITEM_NODES, transitions)

    # Assert
    reference.random(len(transitions))
    assert generator.random() == reference.random()


def test_same_seed_gives_same_adjacency() -> None:
    # Arrange
    first = _builder(THREE_ITEM_KNOWLEDGE, augmentation_probability=0.5, seed=11)
    second = _builder(THREE_ITEM_KNOWLEDGE, augmentation_probability=0.5, seed=11)
    transitions = [(1, 2), (2, 1), (1, 3), (3, 1), (1, 2)]

    # Act
    first_incoming, first_outgoing = first.build(THREE_ITEM_NODES, transitions)
    second_incoming, second_outgoing = second.build(THREE_ITEM_NODES, transitions)

    # Assert
    np.testing.assert_array_equal(first_incoming, second_incoming)
    np.testing.assert_array_equal(first_outgoing, second_outgoing)


@pytest.mark.parametrize("augmentation_probability", [-0.1, 1.1])
def test_rejects_augmentation_probability_outside_unit_interval(augmentation_probability: float) -> None:
    # Arrange / Act / Assert
    with pytest.raises(ValueError, match="augmentation_probability"):
        _builder(THREE_ITEM_KNOWLEDGE, augmentation_probability=augmentation_probability)
