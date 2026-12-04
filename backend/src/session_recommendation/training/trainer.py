from dataclasses import dataclass
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback, EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import Logger, WandbLogger


@dataclass(frozen=True, slots=True)
class TrainerConfig:
    max_epochs: int
    patience: int
    checkpoint_dir: Path
    accelerator: str = "auto"


@dataclass(frozen=True, slots=True)
class TrackingConfig:
    project: str
    entity: str


def build_trainer(config: TrainerConfig, logger: Logger | bool) -> pl.Trainer:
    """With `logger=False` the learning rate is not monitored, because Lightning's monitor requires a logger."""
    callbacks: list[Callback] = [
        EarlyStopping(monitor="val_hit", patience=config.patience, mode="max", check_finite=True),
        ModelCheckpoint(dirpath=config.checkpoint_dir, monitor="val_loss", mode="min"),
    ]
    if logger:
        callbacks.append(LearningRateMonitor())
    return pl.Trainer(max_epochs=config.max_epochs, accelerator=config.accelerator, callbacks=callbacks, logger=logger)


def build_wandb_logger(tracking: TrackingConfig, run_name: str | None) -> WandbLogger:
    """The logger owns the W&B run; read its id from `logger.version`."""
    logger = WandbLogger(project=tracking.project, entity=tracking.entity, name=run_name, log_model=True)
    logger.experiment.define_metric("val_loss", summary="min")
    logger.experiment.define_metric("val_hit", summary="max")
    logger.experiment.define_metric("val_mrr", summary="max")
    return logger
