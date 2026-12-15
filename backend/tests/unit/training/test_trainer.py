from argparse import Namespace
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from pytorch_lightning.accelerators.cpu import CPUAccelerator
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import Logger

from session_recommendation.training.trainer import TrainerConfig, build_trainer


def test_build_trainer_wires_early_stopping_and_checkpoint() -> None:
    # Arrange
    config = TrainerConfig(max_epochs=3, patience=5, checkpoint_dir=Path("/outputs/checkpoints"), accelerator="cpu")

    # Act
    trainer = build_trainer(config, logger=False)

    # Assert
    early_stopping = trainer.early_stopping_callback
    checkpoint = trainer.checkpoint_callback
    assert early_stopping is not None
    assert isinstance(checkpoint, ModelCheckpoint)
    assert (early_stopping.monitor, early_stopping.mode, early_stopping.patience) == ("val_hit", "max", 5)
    assert (checkpoint.monitor, checkpoint.mode) == ("val_loss", "min")
    assert checkpoint.dirpath == str(Path("/outputs/checkpoints"))
    assert trainer.max_epochs == 3


class _SilentLogger(Logger):
    @property
    def name(self) -> str:
        return "silent"

    @property
    def version(self) -> str:
        return "0"

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        pass

    def log_hyperparams(self, params: dict[str, Any] | Namespace, *args: Any, **kwargs: Any) -> None:
        pass


@pytest.mark.parametrize(("logger", "monitors_learning_rate"), [(False, False), (_SilentLogger(), True)])
def test_build_trainer_monitors_learning_rate_only_with_a_logger(
    logger: Logger | bool, monitors_learning_rate: bool
) -> None:
    # Arrange
    config = TrainerConfig(max_epochs=1, patience=2, checkpoint_dir=Path("/outputs/checkpoints"), accelerator="cpu")

    # Act
    trainer = build_trainer(config, logger=logger)

    # Assert
    # Lightning assigns Trainer.callbacks in its callback connector, out of pyright's sight.
    callbacks = trainer.callbacks  # pyright: ignore[reportAttributeAccessIssue]
    callback_types = {type(callback) for callback in callbacks}
    assert (LearningRateMonitor in callback_types) is monitors_learning_rate
    assert {EarlyStopping, ModelCheckpoint} <= callback_types


def test_build_trainer_uses_the_configured_accelerator() -> None:
    # Arrange
    config = TrainerConfig(max_epochs=1, patience=2, checkpoint_dir=Path("/outputs/checkpoints"), accelerator="cpu")

    # Act
    trainer = build_trainer(config, logger=False)

    # Assert
    assert isinstance(trainer.accelerator, CPUAccelerator)
