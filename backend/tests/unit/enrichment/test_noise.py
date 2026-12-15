from collections.abc import Sequence

import numpy as np
import pytest

from session_recommendation.enrichment.noise import NoisyAdjacency
from session_recommendation.session_graph.adjacency import AdjacencyBuilder

NODES = np.asarray([0, 1, 2, 3], dtype=np.int64)
TRANSITIONS = [(1, 2), (2, 3)]


class _FixedAdjacency:
    def __init__(self, incoming: np.ndarray, outgoing: np.ndarray) -> None:
        self.incoming = incoming
        self.outgoing = outgoing

    def build(self, nodes: np.ndarray, transitions: Sequence[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
        return self.incoming, self.outgoing


def _noisy(
    inner: AdjacencyBuilder, rng: np.random.Generator, *, noise_probability: float = 1.0, std: float = 1.0
) -> NoisyAdjacency:
    return NoisyAdjacency(inner, noise_probability=noise_probability, mean=0.01, std=std, rng=rng)


def test_zero_std_returns_inner_matrices_without_drawing() -> None:
    # Arrange
    inner = _FixedAdjacency(np.eye(4), 2 * np.eye(4))
    generator = np.random.default_rng(1)
    builder = _noisy(inner, generator, std=0.0)

    # Act
    incoming, outgoing = builder.build(NODES, TRANSITIONS)

    # Assert
    np.testing.assert_array_equal(incoming, np.eye(4))
    np.testing.assert_array_equal(outgoing, 2 * np.eye(4))
    assert generator.random() == np.random.default_rng(1).random()


def test_noise_reaches_every_entry_outside_padding_row_and_column() -> None:
    # Arrange
    inner = _FixedAdjacency(np.zeros((4, 4)), np.zeros((4, 4)))
    builder = _noisy(inner, np.random.default_rng(2))

    # Act
    incoming, outgoing = builder.build(NODES, TRANSITIONS)

    # Assert
    for matrix in (incoming, outgoing):
        assert np.all(matrix[0, :] == 0.0)
        assert np.all(matrix[:, 0] == 0.0)
        assert np.all(matrix[1:, 1:] != 0.0)


def test_noise_leaves_inner_matrices_unmodified() -> None:
    # Arrange
    inner = _FixedAdjacency(np.zeros((4, 4)), np.zeros((4, 4)))
    builder = _noisy(inner, np.random.default_rng(2))

    # Act
    builder.build(NODES, TRANSITIONS)

    # Assert
    np.testing.assert_array_equal(inner.incoming, np.zeros((4, 4)))
    np.testing.assert_array_equal(inner.outgoing, np.zeros((4, 4)))


def test_zero_noise_probability_leaves_inner_matrices_unchanged() -> None:
    # Arrange
    inner = _FixedAdjacency(np.eye(4), 2 * np.eye(4))
    builder = _noisy(inner, np.random.default_rng(3), noise_probability=0.0)

    # Act
    incoming, outgoing = builder.build(NODES, TRANSITIONS)

    # Assert
    np.testing.assert_array_equal(incoming, np.eye(4))
    np.testing.assert_array_equal(outgoing, 2 * np.eye(4))


def test_noise_reaches_about_noise_probability_of_non_padding_entries() -> None:
    # Arrange
    # 100 x 100 non-padding entries per matrix give a binomial standard deviation
    # of about 0.005 around 0.3, so 0.03 is a margin of six deviations.
    node_count = 101
    inner = _FixedAdjacency(np.zeros((node_count, node_count)), np.zeros((node_count, node_count)))
    builder = _noisy(inner, np.random.default_rng(8), noise_probability=0.3)
    nodes = np.arange(node_count, dtype=np.int64)

    # Act
    incoming, outgoing = builder.build(nodes, TRANSITIONS)

    # Assert
    for matrix in (incoming, outgoing):
        assert np.mean(matrix[1:, 1:] != 0.0) == pytest.approx(0.3, abs=0.03)
        assert np.all(matrix[0, :] == 0.0)
        assert np.all(matrix[:, 0] == 0.0)


def test_same_seed_gives_same_noise() -> None:
    # Arrange
    inner = _FixedAdjacency(np.eye(4), np.eye(4))
    first = _noisy(inner, np.random.default_rng(9), noise_probability=0.5)
    second = _noisy(inner, np.random.default_rng(9), noise_probability=0.5)

    # Act
    first_incoming, first_outgoing = first.build(NODES, TRANSITIONS)
    second_incoming, second_outgoing = second.build(NODES, TRANSITIONS)

    # Assert
    np.testing.assert_array_equal(first_incoming, second_incoming)
    np.testing.assert_array_equal(first_outgoing, second_outgoing)
    assert not np.array_equal(first_incoming, np.eye(4))


@pytest.mark.parametrize(("noise_probability", "std"), [(-0.1, 1.0), (1.1, 1.0), (0.5, -1.0)])
def test_rejects_invalid_noise_parameters(noise_probability: float, std: float) -> None:
    # Arrange
    inner = _FixedAdjacency(np.eye(4), np.eye(4))

    # Act / Assert
    with pytest.raises(ValueError, match="noise_probability|std"):
        _noisy(inner, np.random.default_rng(0), noise_probability=noise_probability, std=std)
