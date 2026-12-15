import json
from dataclasses import replace
from pathlib import Path

import pytest

from session_recommendation.enrichment.normalization import AdjacencyNormalization
from session_recommendation.experiments.run_config import (
    DataConfig,
    EnrichmentConfig,
    EnrichmentKind,
    ModelName,
    NoiseConfig,
    TrainingRunConfig,
    run_config_from_json,
    run_config_to_json,
)
from session_recommendation.models.config import RecommenderConfig
from session_recommendation.models.weight_init import WeightInit
from session_recommendation.training.module import LearningRateSchedule, OptimizationConfig
from session_recommendation.training.trainer import TrackingConfig

BASELINE = TrainingRunConfig(
    model=ModelName.TAGNN,
    recommender=RecommenderConfig(hidden_size=8, propagation_steps=2, hybrid=False, weight_init=WeightInit.UNIFORM),
    item_count=31,
    data=DataConfig(dataset="sample", dataset_dir=Path("/data/sample"), batch_size=16, validation_portion=0.2),
    optimization=OptimizationConfig(schedule=LearningRateSchedule.MULTISTEP, milestones=(2, 5)),
    max_epochs=3,
    patience=4,
    seed=7,
    tracking=None,
    enrichment=None,
)
ENRICHED = replace(
    BASELINE,
    tracking=TrackingConfig(project="project", entity="entity"),
    enrichment=EnrichmentConfig(
        kind=EnrichmentKind.CLUSTER_DISTANCE,
        source=Path("/outputs/knowledge/run-kmeans-4"),
        augmentation_probability=0.5,
        normalization=AdjacencyNormalization.CLIPPED_TOTAL,
        clip_threshold=2.0,
        prenormalized_distances=True,
        noise=NoiseConfig(probability=0.1, mean=0.01, std=0.2),
    ),
)


@pytest.mark.parametrize("config", [BASELINE, ENRICHED])
def test_run_config_round_trips_through_json_text(config: TrainingRunConfig) -> None:
    # Arrange
    text = json.dumps(run_config_to_json(config))

    # Act
    restored = run_config_from_json(json.loads(text))

    # Assert
    assert restored == config


def test_run_config_json_stores_enum_values_and_paths_as_strings() -> None:
    # Arrange
    config = ENRICHED

    # Act
    data = run_config_to_json(config)

    # Assert
    assert data["model"] == "tagnn"
    assert data["recommender"]["weight_init"] == "uniform"
    assert data["optimization"]["schedule"] == "multistep"
    assert data["optimization"]["milestones"] == [2, 5]
    assert data["enrichment"]["kind"] == "cluster-distance"
    assert data["enrichment"]["normalization"] == "clipped_total"
    assert data["enrichment"]["source"] == "/outputs/knowledge/run-kmeans-4"
