import json
import logging
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.loggers import WandbLogger
from torch.utils.data import DataLoader

from session_recommendation.data.batch_sampler import SessionBatchSampler
from session_recommendation.data.item_count import item_count
from session_recommendation.data.sessions import SessionSplit
from session_recommendation.data.split_loading import SplitName, load_split
from session_recommendation.data.validation import split_validation
from session_recommendation.experiments.run_config import TrainingRunConfig, run_config_to_json
from session_recommendation.experiments.run_directory import RunDirectory, run_directory_for
from session_recommendation.models.protocol import SessionRecommender
from session_recommendation.session_graph.adjacency import AdjacencyBuilder
from session_recommendation.session_graph.batch import SessionGraphBatch
from session_recommendation.session_graph.degree_normalized_adjacency import DegreeNormalizedAdjacency
from session_recommendation.session_graph.session_graph_dataset import SessionGraphDataset
from session_recommendation.training.module import SessionRecommenderModule
from session_recommendation.training.trainer import TrackingConfig, TrainerConfig, build_trainer, build_wandb_logger

logger = logging.getLogger(__name__)

_LOCAL_RUN_ID_LENGTH = 8


@dataclass(frozen=True, slots=True, eq=False)
class SeededGenerators:
    numpy: np.random.Generator
    torch: torch.Generator


def seeded_generators(seed: int) -> SeededGenerators:
    """The generators passed into the library, after seeding Lightning's own randomness."""
    pl.seed_everything(seed)
    return SeededGenerators(numpy=np.random.default_rng(seed), torch=torch.Generator().manual_seed(seed))


@dataclass(frozen=True, slots=True)
class TrainingSplits:
    train: SessionSplit
    validation: SessionSplit
    test: SessionSplit

    @property
    def item_count(self) -> int:
        return item_count(self.train, self.validation, self.test)


def load_training_splits(dataset_dir: Path, validation_portion: float, rng: np.random.Generator) -> TrainingSplits:
    train, validation = split_validation(load_split(dataset_dir, SplitName.TRAIN), validation_portion, rng)
    return TrainingSplits(train=train, validation=validation, test=load_split(dataset_dir, SplitName.TEST))


def train_and_test(
    config: TrainingRunConfig,
    model: SessionRecommender,
    train_adjacency: AdjacencyBuilder,
    splits: TrainingSplits,
    generators: SeededGenerators,
    outputs_dir: Path,
    accelerator: str,
) -> RunDirectory:
    """Train on `train_adjacency` graphs, then test the best checkpoint on the test split.

    Validation and test graphs always use the plain SR-GNN adjacency, as in the
    thesis, so an enriched run is evaluated on the same graphs as a baseline.
    The caller builds `model`, before this draws from the shared generators.
    """
    if model.item_count != config.item_count:
        raise ValueError(f"the model covers {model.item_count} item ids but the run config has {config.item_count}")
    torch.set_float32_matmul_precision("medium")
    wandb_logger = _wandb_logger(config.tracking)
    run_id = _run_id(wandb_logger)
    run_directory = run_directory_for(outputs_dir, run_id)
    run_directory.path.mkdir(parents=True)
    config_json = run_config_to_json(config)
    run_directory.config_file.write_text(json.dumps(config_json, indent=2))
    if wandb_logger is not None:
        wandb_logger.log_hyperparams(config_json)
    logger.info("Run %s writes to %s", run_id, run_directory.path)

    module = SessionRecommenderModule(model, config.optimization)
    trainer = build_trainer(
        TrainerConfig(
            max_epochs=config.max_epochs,
            patience=config.patience,
            checkpoint_dir=run_directory.checkpoints_dir,
            accelerator=accelerator,
        ),
        wandb_logger if wandb_logger is not None else False,
    )
    plain_adjacency = DegreeNormalizedAdjacency()
    batch_size, rng = config.data.batch_size, generators.numpy
    trainer.fit(
        module,
        train_dataloaders=session_loader(splits.train, train_adjacency, batch_size, rng, shuffle=True),
        val_dataloaders=session_loader(splits.validation, plain_adjacency, batch_size, rng, shuffle=False),
    )
    trainer.test(
        module,
        dataloaders=session_loader(splits.test, plain_adjacency, batch_size, rng, shuffle=False),
        ckpt_path="best",
    )
    if wandb_logger is not None:
        wandb_logger.experiment.finish()
    logger.info("Run %s finished", run_id)
    return run_directory


def _wandb_logger(tracking: TrackingConfig | None) -> WandbLogger | None:
    return build_wandb_logger(tracking, run_name=None) if tracking is not None else None


def _run_id(wandb_logger: WandbLogger | None) -> str:
    if wandb_logger is None:
        return uuid4().hex[:_LOCAL_RUN_ID_LENGTH]
    if wandb_logger.version is None:
        raise RuntimeError("the W&B run has no id")
    return wandb_logger.version


def session_loader(
    split: SessionSplit, adjacency: AdjacencyBuilder, batch_size: int, rng: np.random.Generator, shuffle: bool
) -> DataLoader[SessionGraphBatch]:
    dataset = SessionGraphDataset(split, adjacency)
    # No worker processes: each would get a copy of the adjacency builder's generator and repeat its draws.
    return DataLoader(
        dataset,
        batch_size=None,
        sampler=SessionBatchSampler(dataset, batch_size, rng, shuffle=shuffle),
        num_workers=0,
    )
