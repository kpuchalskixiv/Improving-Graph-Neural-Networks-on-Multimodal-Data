import torch

from session_recommendation.experiments.run_config import ModelName
from session_recommendation.models.config import RecommenderConfig
from session_recommendation.models.protocol import SessionRecommender
from session_recommendation.models.srgnn import SRGNN
from session_recommendation.models.tagnn import TAGNN


def build_recommender(
    model: ModelName, config: RecommenderConfig, item_count: int, *, generator: torch.Generator
) -> SessionRecommender:
    match model:
        case ModelName.SRGNN:
            return SRGNN(config, item_count, generator=generator)
        case ModelName.TAGNN:
            return TAGNN(config, item_count, generator=generator)
