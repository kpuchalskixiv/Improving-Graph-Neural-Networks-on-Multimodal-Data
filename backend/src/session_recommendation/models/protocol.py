from abc import ABC, abstractmethod

import torch
from torch import nn

from session_recommendation.session_graph.batch import SessionGraphBatch


class SessionRecommender(nn.Module, ABC):
    """A model that scores every item as the next click of a session.

    `item_count` counts the padding item 0, so real items are 1..item_count-1.
    `item_embedding` is the item embedding table, indexed by item id; training
    freezes and unfreezes it, and knowledge extraction reads it. Subclasses set
    both in `__init__`.
    """

    item_count: int
    item_embedding: nn.Embedding

    @abstractmethod
    def score(self, batch: SessionGraphBatch) -> torch.Tensor:
        """Unnormalised scores, float [B, item_count - 1]; column k scores item k + 1."""

    @abstractmethod
    def session_embeddings(self, batch: SessionGraphBatch) -> torch.Tensor:
        """The session representation the scores are computed from, float [B, hidden]."""

    def item_embeddings(self) -> torch.Tensor:
        """Item embeddings indexed by item id, padding row included, float [item_count, hidden].

        The result shares storage and autograd history with the model; detach it before using it outside training.
        """
        return self.item_embedding.weight
