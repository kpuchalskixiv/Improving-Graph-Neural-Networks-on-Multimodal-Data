from dataclasses import dataclass
from typing import Self

import torch


@dataclass(frozen=True, slots=True, eq=False)
class SessionGraphBatch:
    """One batch of session graphs, ready for a `SessionRecommender`.

    B is the batch size, L the longest session in the batch (plus one padding
    position) and N the largest number of distinct items in a session, padding
    item included.

    - `items`: long [B, N], the distinct item ids of each session in ascending
      order, so the padding item 0 is always at local node 0; rows are padded
      with 0.
    - `adjacency`: float [B, N, 2N], `[incoming | outgoing]` as returned by an
      `AdjacencyBuilder`, zero-padded.
    - `alias_indices`: long [B, L], the local node index of each click.
    - `mask`: bool [B, L], True for real clicks.
    - `targets`: long [B], the item id clicked next (1-based).
    """

    items: torch.Tensor
    adjacency: torch.Tensor
    alias_indices: torch.Tensor
    mask: torch.Tensor
    targets: torch.Tensor

    def to(self, device: torch.device | str) -> Self:
        return type(self)(
            items=self.items.to(device),
            adjacency=self.adjacency.to(device),
            alias_indices=self.alias_indices.to(device),
            mask=self.mask.to(device),
            targets=self.targets.to(device),
        )

    def __len__(self) -> int:
        return self.targets.shape[0]
