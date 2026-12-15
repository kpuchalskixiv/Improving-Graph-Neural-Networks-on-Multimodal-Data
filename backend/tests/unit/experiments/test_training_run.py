from pathlib import Path

import pytest

from session_recommendation.data.sessions import SessionSplit
from session_recommendation.experiments.model_building import build_recommender
from session_recommendation.experiments.run_config import DataConfig, ModelName, TrainingRunConfig
from session_recommendation.experiments.training_run import TrainingSplits, seeded_generators, train_and_test
from session_recommendation.models.config import RecommenderConfig
from session_recommendation.models.weight_init import WeightInit
from session_recommendation.session_graph.degree_normalized_adjacency import DegreeNormalizedAdjacency
from session_recommendation.training.module import OptimizationConfig

CONFIG = TrainingRunConfig(
    model=ModelName.SRGNN,
    recommender=RecommenderConfig(hidden_size=4, propagation_steps=1, hybrid=False, weight_init=WeightInit.UNIFORM),
    item_count=11,
    data=DataConfig(dataset="sample", dataset_dir=Path("/data/sample"), batch_size=4, validation_portion=0.2),
    optimization=OptimizationConfig(),
    max_epochs=1,
    patience=1,
    seed=0,
    tracking=None,
    enrichment=None,
)


def test_train_and_test_rejects_a_model_with_another_item_count() -> None:
    # Arrange
    generators = seeded_generators(0)
    model = build_recommender(CONFIG.model, CONFIG.recommender, CONFIG.item_count + 1, generator=generators.torch)
    split = SessionSplit(sessions=[], targets=[])

    # Act / Assert
    with pytest.raises(ValueError, match="12 item ids"):
        train_and_test(
            CONFIG,
            model,
            DegreeNormalizedAdjacency(),
            TrainingSplits(train=split, validation=split, test=split),
            generators,
            Path("/unused"),
            "cpu",
        )
