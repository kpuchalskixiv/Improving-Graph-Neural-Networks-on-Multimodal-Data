import numpy as np
import pytest
import torch

from session_recommendation.data.sessions import SessionSplit
from session_recommendation.session_graph.degree_normalized_adjacency import DegreeNormalizedAdjacency
from session_recommendation.session_graph.session_graph_dataset import SessionGraphDataset


def _dataset(sessions: list[list[int]]) -> SessionGraphDataset:
    split = SessionSplit(sessions=sessions, targets=[9] * len(sessions))
    return SessionGraphDataset(split, DegreeNormalizedAdjacency())


def test_batch_has_expected_dtypes_and_length() -> None:
    # Arrange
    dataset = _dataset([[3, 5], [5, 3, 3]])

    # Act
    batch = dataset[[0, 1]]

    # Assert
    assert len(dataset) == 2
    assert len(batch) == 2
    assert batch.items.dtype == torch.long
    assert batch.adjacency.dtype == torch.float32
    assert batch.alias_indices.dtype == torch.long
    assert batch.mask.dtype == torch.bool
    assert batch.targets.tolist() == [9, 9]


def test_alias_indices_items_and_mask_with_padding() -> None:
    # Arrange
    dataset = _dataset([[7, 4, 7], [4]])

    # Act
    batch = dataset[np.array([0, 1])]

    # Assert: longest session 3 plus one padding column
    assert batch.items.tolist() == [[0, 4, 7], [0, 4, 0]]
    assert batch.alias_indices.tolist() == [[2, 1, 2, 0], [1, 0, 0, 0]]
    assert batch.mask.tolist() == [[True, True, True, False], [True, False, False, False]]


def test_adjacency_is_incoming_then_outgoing_zero_padded() -> None:
    # Arrange: session 2 3 2 -> nodes [0, 2, 3], edges 2->3, 3->2; second session has fewer nodes
    dataset = _dataset([[2, 3, 2], [2, 2]])

    # Act
    batch = dataset[[0, 1]]

    # Assert
    assert batch.adjacency.shape == (2, 3, 6)
    assert batch.adjacency[0].tolist() == [[0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 1], [0, 1, 0, 0, 1, 0]]
    assert batch.adjacency[1].tolist() == [[0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0]]


def test_integer_index_gives_single_session_batch() -> None:
    # Arrange
    dataset = _dataset([[1, 2], [3]])

    # Act
    batch = dataset[1]

    # Assert
    assert batch.items.tolist() == [[0, 3]]


def test_batch_of_equally_long_sessions_keeps_every_click() -> None:
    # Arrange: no column of the batch is empty, which the thesis argmin trimming mishandled
    dataset = _dataset([[1, 2, 3], [4, 5, 6]])

    # Act
    batch = dataset[[0, 1]]

    # Assert
    assert batch.alias_indices.shape == (2, 4)
    assert batch.mask.sum(dim=1).tolist() == [3, 3]


def test_empty_session_is_rejected() -> None:
    # Arrange
    split = SessionSplit(sessions=[[1], []], targets=[2, 3])

    # Act / Assert
    with pytest.raises(ValueError, match="empty"):
        SessionGraphDataset(split, DegreeNormalizedAdjacency())
