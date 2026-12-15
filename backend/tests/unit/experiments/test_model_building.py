import pytest
import torch

from session_recommendation.experiments.model_building import build_recommender
from session_recommendation.experiments.run_config import ModelName
from session_recommendation.models.config import RecommenderConfig
from session_recommendation.models.srgnn import SRGNN
from session_recommendation.models.tagnn import TAGNN
from session_recommendation.models.weight_init import WeightInit

CONFIG = RecommenderConfig(hidden_size=4, propagation_steps=1, hybrid=True, weight_init=WeightInit.NORMAL)


@pytest.mark.parametrize(("model", "model_type"), [(ModelName.SRGNN, SRGNN), (ModelName.TAGNN, TAGNN)])
def test_build_recommender_builds_the_named_model(model: ModelName, model_type: type) -> None:
    # Arrange
    generator = torch.Generator().manual_seed(0)

    # Act
    recommender = build_recommender(model, CONFIG, item_count=6, generator=generator)

    # Assert
    assert isinstance(recommender, model_type)
    assert recommender.item_embeddings().shape == (6, 4)
