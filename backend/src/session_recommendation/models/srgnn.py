import torch

from session_recommendation.models.config import RecommenderConfig
from session_recommendation.models.gated_graph_recommender import GatedGraphRecommender
from session_recommendation.session_graph.batch import SessionGraphBatch


class SRGNN(GatedGraphRecommender):
    """Session-based recommendation with graph neural networks (Wu et al., 2019)."""

    def __init__(
        self,
        config: RecommenderConfig,
        item_count: int,
        initial_item_embeddings: torch.Tensor | None = None,
        *,
        generator: torch.Generator,
    ) -> None:
        super().__init__(config, item_count, softmax_attention=False)
        self._initialize_weights(initial_item_embeddings, generator)

    def score(self, batch: SessionGraphBatch) -> torch.Tensor:
        return torch.matmul(self.session_embeddings(batch), self.item_embedding.weight[1:].transpose(1, 0))
