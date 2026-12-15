from collections.abc import Sequence

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset

from session_recommendation.data.sessions import SessionSplit
from session_recommendation.session_graph.adjacency import AdjacencyBuilder
from session_recommendation.session_graph.batch import SessionGraphBatch

_PADDING_ITEM = 0


class SessionGraphDataset(Dataset[SessionGraphBatch]):
    """Yields one `SessionGraphBatch` per list of session indices.

    Use with a DataLoader of `batch_size=None` and a batch sampler. Clicks are
    stored flat with per-session offsets; the dense padded block is built per
    batch. Builder output (float64) is stored as float32 in the batch.
    """

    def __init__(self, split: SessionSplit, adjacency_builder: AdjacencyBuilder) -> None:
        self._adjacency_builder = adjacency_builder
        self._lengths = np.fromiter((len(session) for session in split.sessions), dtype=np.int64, count=len(split))
        if (self._lengths == 0).any():
            raise ValueError("sessions must not be empty")
        self._offsets = np.concatenate([[0], np.cumsum(self._lengths)])
        self._clicks = np.fromiter(
            (item for session in split.sessions for item in session), dtype=np.int32, count=int(self._offsets[-1])
        )
        self._targets = np.asarray(split.targets, dtype=np.int64)

    def __len__(self) -> int:
        return len(self._lengths)

    def __getitem__(self, indices: int | Sequence[int] | NDArray[np.integer]) -> SessionGraphBatch:
        rows = np.atleast_1d(np.asarray(indices, dtype=np.int64))
        lengths = self._lengths[rows]
        # Trim to the true longest session; one extra padding column guarantees item 0 is a node.
        # The thesis `argmin` trimming dropped real clicks when no column of the batch was empty.
        width = int(lengths.max())
        clicks = np.full((len(rows), width + 1), _PADDING_ITEM, dtype=np.int64)
        for row, (start, length) in enumerate(zip(self._offsets[rows], lengths, strict=True)):
            clicks[row, :length] = self._clicks[start : start + length]
        mask = np.arange(width + 1) < lengths[:, None]

        session_nodes = [np.unique(session_clicks) for session_clicks in clicks]
        node_count = max(len(nodes) for nodes in session_nodes)
        items = np.zeros((len(rows), node_count), dtype=np.int64)
        adjacency = np.zeros((len(rows), node_count, 2 * node_count), dtype=np.float32)
        alias_indices = np.zeros(clicks.shape, dtype=np.int64)

        for row, (session_clicks, nodes, length) in enumerate(zip(clicks, session_nodes, lengths, strict=True)):
            size = len(nodes)
            local = np.searchsorted(nodes, session_clicks)
            transitions = list(zip(local[: length - 1].tolist(), local[1:length].tolist(), strict=True))
            incoming, outgoing = self._adjacency_builder.build(nodes, transitions)
            items[row, :size] = nodes
            alias_indices[row] = local
            adjacency[row, :size, :size] = incoming
            adjacency[row, :size, node_count : node_count + size] = outgoing

        return SessionGraphBatch(
            items=torch.from_numpy(items),
            adjacency=torch.from_numpy(adjacency),
            alias_indices=torch.from_numpy(alias_indices),
            mask=torch.from_numpy(mask),
            targets=torch.from_numpy(self._targets[rows]),
        )
