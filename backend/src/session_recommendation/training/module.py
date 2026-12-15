from dataclasses import asdict, dataclass
from enum import Enum

import pytorch_lightning as pl
import torch
from torch import nn

from session_recommendation.evaluation.metrics import hit_rate_at_k, mean_reciprocal_rank_at_k
from session_recommendation.models.protocol import SessionRecommender
from session_recommendation.session_graph.batch import SessionGraphBatch

METRIC_CUTOFF = 20


class LearningRateSchedule(Enum):
    PLATEAU = "plateau"
    STEP = "step"
    MULTISTEP = "multistep"


@dataclass(frozen=True, slots=True)
class OptimizationConfig:
    """`unfreeze_epoch` 0 never freezes the item embeddings; otherwise they are frozen until that epoch starts."""

    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    schedule: LearningRateSchedule = LearningRateSchedule.STEP
    decay_factor: float = 0.1
    decay_step: int = 3
    milestones: tuple[int, ...] = ()
    unfreeze_epoch: int = 0


def build_scheduler(
    optimizer: torch.optim.Optimizer, config: OptimizationConfig
) -> torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau:
    match config.schedule:
        case LearningRateSchedule.PLATEAU:
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, patience=config.decay_step, factor=config.decay_factor, cooldown=1
            )
        case LearningRateSchedule.STEP:
            return torch.optim.lr_scheduler.StepLR(optimizer, step_size=config.decay_step, gamma=config.decay_factor)
        case LearningRateSchedule.MULTISTEP:
            return torch.optim.lr_scheduler.MultiStepLR(
                optimizer, milestones=list(config.milestones), gamma=config.decay_factor
            )


class SessionRecommenderModule(pl.LightningModule):
    def __init__(self, model: SessionRecommender, optimization: OptimizationConfig) -> None:
        super().__init__()
        self.model = model
        self.optimization = optimization
        self.loss_function = nn.CrossEntropyLoss()
        self.save_hyperparameters({"optimization": {**asdict(optimization), "schedule": optimization.schedule.value}})
        if optimization.unfreeze_epoch > 0:
            self.freeze_embeddings()

    def freeze_embeddings(self) -> None:
        self.model.item_embedding.requires_grad_(False)

    def unfreeze_embeddings(self) -> None:
        self.model.item_embedding.requires_grad_(True)

    def on_train_epoch_start(self) -> None:
        if self.optimization.unfreeze_epoch > 0 and self.current_epoch == self.optimization.unfreeze_epoch:
            self.unfreeze_embeddings()

    def training_step(self, batch: SessionGraphBatch, batch_idx: int) -> torch.Tensor:
        loss = self.loss_function(self.model.score(batch), batch.targets - 1)
        self.log("train_loss", loss, prog_bar=True, batch_size=len(batch))
        return loss

    def validation_step(self, batch: SessionGraphBatch, batch_idx: int) -> None:
        self._evaluate(batch, "val")

    def test_step(self, batch: SessionGraphBatch, batch_idx: int) -> None:
        self._evaluate(batch, "test")

    def predict_step(self, batch: SessionGraphBatch, batch_idx: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        top_columns = self.model.score(batch).topk(METRIC_CUTOFF).indices
        return top_columns + 1, batch.targets

    def _evaluate(self, batch: SessionGraphBatch, stage: str) -> None:
        scores = self.model.score(batch)
        loss = self.loss_function(scores, batch.targets - 1)
        size = len(batch)
        self.log(f"{stage}_loss", loss, prog_bar=True, batch_size=size)
        self.log(f"{stage}_hit", hit_rate_at_k(scores, batch.targets, METRIC_CUTOFF), prog_bar=True, batch_size=size)
        self.log(
            f"{stage}_mrr",
            mean_reciprocal_rank_at_k(scores, batch.targets, METRIC_CUTOFF),
            prog_bar=True,
            batch_size=size,
        )

    def configure_optimizers(self):  # noqa: ANN201
        optimizer = torch.optim.Adam(
            self.parameters(), lr=self.optimization.learning_rate, weight_decay=self.optimization.weight_decay
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": build_scheduler(optimizer, self.optimization),
                "monitor": "val_loss",
                "interval": "epoch",
                "frequency": 1,
                "name": "scheduler_lr",
            },
        }
