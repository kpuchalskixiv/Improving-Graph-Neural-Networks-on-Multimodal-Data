from dataclasses import dataclass

from session_recommendation.models.weight_init import WeightInit


@dataclass(frozen=True, slots=True)
class RecommenderConfig:
    """Hyperparameters shared by the gated-graph recommenders (SR-GNN and TAGNN)."""

    hidden_size: int
    propagation_steps: int
    hybrid: bool
    weight_init: WeightInit
