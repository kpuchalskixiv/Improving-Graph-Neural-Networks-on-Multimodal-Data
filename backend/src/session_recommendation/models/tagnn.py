import torch
from torch import nn
from torch.nn import functional

from session_recommendation.models.config import RecommenderConfig
from session_recommendation.models.gated_graph_recommender import GatedGraphRecommender
from session_recommendation.session_graph.batch import SessionGraphBatch


class TAGNN(GatedGraphRecommender):
    """Target attentive graph neural network (Yu et al., 2020).

    Each candidate item attends over the session's clicks, so the score is not a
    plain dot product with `session_embeddings`. The final product runs in
    float16, as in the thesis code.
    """

    def __init__(
        self,
        config: RecommenderConfig,
        item_count: int,
        initial_item_embeddings: torch.Tensor | None = None,
        *,
        generator: torch.Generator,
    ) -> None:
        super().__init__(config, item_count, softmax_attention=True)
        self.target_projection = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self._initialize_weights(initial_item_embeddings, generator)

    def score(self, batch: SessionGraphBatch) -> torch.Tensor:
        click_hidden = self.click_hidden(batch)
        session = self.pool_session(click_hidden, batch.mask)
        candidates = self.item_embedding.weight[1:]
        masked_hidden = click_hidden * batch.mask.unsqueeze(-1).to(click_hidden.dtype)
        click_keys = self.target_projection(masked_hidden)
        target_weights = functional.softmax(candidates @ click_keys.transpose(1, 2), -1)
        target_context = target_weights @ masked_hidden
        combined = session.unsqueeze(1) + target_context
        return torch.sum(combined.to(torch.float16) * candidates.to(torch.float16), -1).to(torch.float32)
