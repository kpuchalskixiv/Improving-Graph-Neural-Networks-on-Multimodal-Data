import torch
from torch import nn

from session_recommendation.models.attention_readout import AttentionReadout
from session_recommendation.models.config import RecommenderConfig
from session_recommendation.models.gated_graph import GatedGraphCell
from session_recommendation.models.protocol import SessionRecommender
from session_recommendation.models.weight_init import initialize_parameters
from session_recommendation.session_graph.batch import SessionGraphBatch


class GatedGraphRecommender(SessionRecommender):
    """Shared backbone of SR-GNN and TAGNN: item embeddings, gated graph propagation, attention readout.

    Subclasses add their own layers, then call `_initialize_weights` last. With `config.hybrid` False no
    hybrid transform is built, so a subclass can apply its own after `readout.attend`.
    """

    def __init__(self, config: RecommenderConfig, item_count: int, softmax_attention: bool) -> None:
        super().__init__()
        self.config = config
        self.item_count = item_count
        self.item_embedding = nn.Embedding(item_count, config.hidden_size)
        self.graph_cell = GatedGraphCell(config.hidden_size, config.propagation_steps)
        self.readout = AttentionReadout(config.hidden_size, softmax_attention)
        self.hybrid_transform = (
            nn.Linear(2 * config.hidden_size, config.hidden_size, bias=True) if config.hybrid else None
        )

    def _initialize_weights(self, initial_item_embeddings: torch.Tensor | None, generator: torch.Generator) -> None:
        initialize_parameters(self, self.config.weight_init, self.config.hidden_size, generator)
        if initial_item_embeddings is not None:
            expected_shape = (self.item_count, self.config.hidden_size)
            if tuple(initial_item_embeddings.shape) != expected_shape:
                raise ValueError(f"initial_item_embeddings must have shape {expected_shape}")
            with torch.no_grad():
                self.item_embedding.weight.copy_(initial_item_embeddings)

    def click_hidden(self, batch: SessionGraphBatch) -> torch.Tensor:
        """Hidden state of every click position, float [B, L, H]."""
        node_hidden = self.graph_cell(batch.adjacency, self.item_embedding(batch.items))
        alias_indices = batch.alias_indices.unsqueeze(-1).expand(-1, -1, node_hidden.shape[-1])
        return torch.gather(node_hidden, 1, alias_indices)

    def pool_session(self, click_hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        attended = self.readout.attend(click_hidden, mask)
        if self.hybrid_transform is None:
            return attended
        last_click = self.readout.last_click_hidden(click_hidden, mask)
        return self.hybrid_transform(torch.cat([attended, last_click], 1))

    def session_embeddings(self, batch: SessionGraphBatch) -> torch.Tensor:
        return self.pool_session(self.click_hidden(batch), batch.mask)
