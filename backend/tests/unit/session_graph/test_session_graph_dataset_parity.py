# Removable together with `session_recommendation/srgnn_datasets.py`.
import numpy as np

from session_recommendation.data.sessions import SessionSplit
from session_recommendation.session_graph.degree_normalized_adjacency import DegreeNormalizedAdjacency
from session_recommendation.session_graph.session_graph_dataset import SessionGraphDataset
from session_recommendation.srgnn_datasets import SRGNN_Map_Dataset

_SESSIONS = [[1, 2, 3, 2], [4, 4, 5], [2, 6], [1, 2, 3, 4, 5, 1], [7]]
_TARGETS = [3, 6, 2, 9, 8]


def test_batches_equal_old_dataset_output() -> None:
    # Arrange: every batch lacks the longest session, where the old trimming is correct
    old = SRGNN_Map_Dataset((_SESSIONS, _TARGETS))
    new = SessionGraphDataset(SessionSplit(_SESSIONS, _TARGETS), DegreeNormalizedAdjacency())

    for indices in ([0, 1, 2], [1, 4], [0, 2, 4], [2]):
        # Act
        alias, adjacency, items, mask, targets = old[np.array(indices)]
        batch = new[indices]

        # Assert
        np.testing.assert_array_equal(batch.alias_indices.numpy(), alias)
        np.testing.assert_allclose(batch.adjacency.numpy(), adjacency)
        np.testing.assert_array_equal(batch.items.numpy(), items)
        np.testing.assert_array_equal(batch.mask.numpy(), mask)
        np.testing.assert_array_equal(batch.targets.numpy(), targets)
