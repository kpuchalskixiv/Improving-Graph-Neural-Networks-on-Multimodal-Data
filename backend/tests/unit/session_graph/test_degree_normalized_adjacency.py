import numpy as np

from session_recommendation.session_graph.degree_normalized_adjacency import DegreeNormalizedAdjacency


def test_repeated_transition_collapses_and_loop_is_kept() -> None:
    # Arrange: session 1 2 2 1 2 over nodes [0, 1, 2]; transitions 1->2, 2->2, 2->1, 1->2
    nodes = np.array([0, 1, 2], dtype=np.int64)
    transitions = [(1, 2), (2, 2), (2, 1), (1, 2)]

    # Act
    incoming, outgoing = DegreeNormalizedAdjacency().build(nodes, transitions)

    # Assert: edges 1->2, 2->1, 2->2 each weight 1; in/out degree of node 2 is 2, of node 1 is 1
    np.testing.assert_allclose(incoming, [[0, 0, 0], [0, 0, 1], [0, 0.5, 0.5]])
    np.testing.assert_allclose(outgoing, [[0, 0, 0], [0, 0, 1], [0, 0.5, 0.5]])


def test_orientation_distinguishes_incoming_from_outgoing() -> None:
    # Arrange: 1->2 and 1->3 only
    nodes = np.array([0, 1, 2, 3], dtype=np.int64)

    # Act
    incoming, outgoing = DegreeNormalizedAdjacency().build(nodes, [(1, 2), (1, 3)])

    # Assert
    np.testing.assert_allclose(incoming[2], [0, 1, 0, 0])
    np.testing.assert_allclose(incoming[3], [0, 1, 0, 0])
    np.testing.assert_allclose(outgoing[1], [0, 0, 0.5, 0.5])
    assert incoming[1].sum() == 0
    assert outgoing[2].sum() == 0


def test_no_transitions_gives_zero_matrices() -> None:
    # Arrange
    nodes = np.array([0, 5], dtype=np.int64)

    # Act
    incoming, outgoing = DegreeNormalizedAdjacency().build(nodes, [])

    # Assert
    assert not incoming.any()
    assert not outgoing.any()
