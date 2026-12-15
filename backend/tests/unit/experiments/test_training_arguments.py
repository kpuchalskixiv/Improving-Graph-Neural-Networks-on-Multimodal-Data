import argparse
from pathlib import Path

import pytest

from session_recommendation.experiments.run_config import ModelName
from session_recommendation.experiments.training_arguments import (
    add_training_arguments,
    parse_training_arguments,
    training_run_config,
)
from session_recommendation.models.weight_init import WeightInit
from session_recommendation.paths import DATASETS_DIR
from session_recommendation.training.module import LearningRateSchedule, OptimizationConfig
from session_recommendation.training.trainer import TrackingConfig


def _parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_training_arguments(parser)
    return parse_training_arguments(parser, argv)


def test_defaults_are_the_thesis_defaults() -> None:
    # Arrange
    arguments = _parse([])

    # Act
    config = training_run_config(arguments, item_count=310, enrichment=None)

    # Assert
    assert config.model is ModelName.SRGNN
    assert (config.recommender.hidden_size, config.recommender.propagation_steps) == (100, 1)
    assert config.recommender.hybrid
    assert config.recommender.weight_init is WeightInit.NORMAL
    assert config.data.dataset_dir == DATASETS_DIR / "sample"
    assert (config.data.batch_size, config.data.validation_portion) == (100, 0.1)
    assert config.optimization == OptimizationConfig(
        learning_rate=1e-3,
        weight_decay=1e-5,
        schedule=LearningRateSchedule.STEP,
        decay_factor=0.1,
        decay_step=3,
        milestones=(2, 5, 8),
        unfreeze_epoch=0,
    )
    assert (config.max_epochs, config.patience, config.item_count) == (30, 10, 310)
    assert config.tracking is None


def test_flags_map_onto_the_configs() -> None:
    # Arrange
    arguments = _parse(
        ["--model", "tagnn", "--dataset", "diginetica", "--dataset-dir", "/data/d", "--hidden-size", "8",
         "--step", "2", "--nonhybrid", "--weight-init", "xavier_normal", "--lr", "0.01", "--l2", "0.001",
         "--lr-scheduler", "plateau", "--lr-dc", "0.5", "--lr-dc-step", "2", "--lr-milestones", "1", "4",
         "--unfreeze-epoch", "2", "--epochs", "5", "--patience", "3", "--batch-size", "16",
         "--valid-portion", "0.2", "--seed", "9", "--tracking", "wandb", "--wandb-project", "p",
         "--wandb-entity", "e"]
    )  # fmt: skip

    # Act
    config = training_run_config(arguments, item_count=40, enrichment=None)

    # Assert
    assert config.model is ModelName.TAGNN
    assert config.recommender.hybrid is False
    assert config.recommender.propagation_steps == 2
    assert config.recommender.weight_init is WeightInit.XAVIER_NORMAL
    assert (config.data.dataset, config.data.dataset_dir) == ("diginetica", Path("/data/d"))
    assert config.optimization == OptimizationConfig(
        learning_rate=0.01,
        weight_decay=0.001,
        schedule=LearningRateSchedule.PLATEAU,
        decay_factor=0.5,
        decay_step=2,
        milestones=(1, 4),
        unfreeze_epoch=2,
    )
    assert (config.max_epochs, config.patience, config.seed) == (5, 3, 9)
    assert config.tracking == TrackingConfig(project="p", entity="e")


@pytest.mark.parametrize(
    "argv",
    [
        ["--lr-dc-step", "10", "--patience", "10"],
        ["--tracking", "wandb", "--wandb-project", "p"],
        ["--tracking", "wandb", "--wandb-entity", "e"],
    ],
)
def test_inconsistent_flags_are_rejected(argv: list[str]) -> None:
    # Arrange
    parser_argv = argv

    # Act
    with pytest.raises(SystemExit) as exit_info:
        _parse(parser_argv)

    # Assert
    assert exit_info.value.code == 2


def test_relative_dataset_dir_is_stored_absolute() -> None:
    # Arrange
    arguments = _parse(["--dataset-dir", "relative/sample"])

    # Act
    config = training_run_config(arguments, item_count=31, enrichment=None)

    # Assert
    assert config.data.dataset_dir == Path.cwd() / "relative" / "sample"
