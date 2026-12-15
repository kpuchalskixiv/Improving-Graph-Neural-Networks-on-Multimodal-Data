import torch
from sklearn.mixture import GaussianMixture
from torch import nn

from session_recommendation.models.config import RecommenderConfig
from session_recommendation.models.gated_graph_recommender import GatedGraphRecommender
from session_recommendation.session_graph.batch import SessionGraphBatch


class GMGNN(GatedGraphRecommender):
    """SR-GNN whose readout also sees a learned embedding of the session's mixture component.

    The component is `gaussian_mixture.predict` on the attention-pooled session vector, which lives in the
    item embedding space the mixture was fitted on. The prediction is a hard, non-differentiable assignment
    computed on the CPU. The session vector is `Linear(cat[attended, last_click, cluster_embedding])`.
    """

    def __init__(
        self,
        config: RecommenderConfig,
        item_count: int,
        gaussian_mixture: GaussianMixture,
        *,
        generator: torch.Generator,
    ) -> None:
        if config.hybrid:
            raise ValueError("GM-GNN builds its own transform, so the config must be non-hybrid")
        super().__init__(config, item_count, softmax_attention=False)
        hidden_size = config.hidden_size
        self.gaussian_mixture = gaussian_mixture
        self.linear_transform = nn.Linear(3 * hidden_size, hidden_size, bias=True)
        self.cluster_embeddings = nn.Embedding(gaussian_mixture.n_components, hidden_size)
        self._initialize_weights(None, generator)

    def pool_session(self, click_hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        attended = self.readout.attend(click_hidden, mask)
        last_click = self.readout.last_click_hidden(click_hidden, mask)
        components = self.gaussian_mixture.predict(attended.detach().cpu().numpy())
        cluster_embedding = self.cluster_embeddings(
            torch.as_tensor(components, dtype=torch.long, device=attended.device)
        )
        return self.linear_transform(torch.cat([attended, last_click, cluster_embedding], 1))

    def score(self, batch: SessionGraphBatch) -> torch.Tensor:
        return torch.matmul(self.session_embeddings(batch), self.item_embedding.weight[1:].transpose(1, 0))
