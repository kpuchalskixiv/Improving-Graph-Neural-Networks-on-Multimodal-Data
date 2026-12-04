import pytest
import torch
from torch import nn

from session_recommendation.models.protocol import SessionRecommender
from session_recommendation.session_graph.batch import SessionGraphBatch
from session_recommendation.training.module import (
    LearningRateSchedule,
    OptimizationConfig,
    SessionRecommenderModule,
    build_scheduler,
)


class _FakeRecommender(SessionRecommender):
    def __init__(self, item_count: int = 6, hidden: int = 4) -> None:
        super().__init__()
        self.item_count = item_count
        self.item_embedding = nn.Embedding(item_count, hidden, padding_idx=0)
        self.output = nn.Linear(hidden, item_count - 1)

    def session_embeddings(self, batch: SessionGraphBatch) -> torch.Tensor:
        return self.item_embedding(batch.items).mean(dim=1)

    def score(self, batch: SessionGraphBatch) -> torch.Tensor:
        return self.output(self.session_embeddings(batch))


def _module(**overrides: object) -> SessionRecommenderModule:
    return SessionRecommenderModule(_FakeRecommender(), OptimizationConfig(**overrides))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("schedule", "expected"),
    [
        (LearningRateSchedule.PLATEAU, torch.optim.lr_scheduler.ReduceLROnPlateau),
        (LearningRateSchedule.STEP, torch.optim.lr_scheduler.StepLR),
        (LearningRateSchedule.MULTISTEP, torch.optim.lr_scheduler.MultiStepLR),
    ],
)
def test_scheduler_selection(schedule: LearningRateSchedule, expected: type) -> None:
    # Arrange
    module = _module(schedule=schedule, milestones=(2, 4))

    # Act
    configured = module.configure_optimizers()

    # Assert
    assert isinstance(configured["lr_scheduler"]["scheduler"], expected)
    assert configured["lr_scheduler"]["monitor"] == "val_loss"


def test_multistep_uses_milestones() -> None:
    # Arrange
    module = _module(schedule=LearningRateSchedule.MULTISTEP, milestones=(2, 4))
    optimizer = torch.optim.Adam(module.parameters())

    # Act
    scheduler = build_scheduler(optimizer, module.optimization)

    # Assert
    assert isinstance(scheduler, torch.optim.lr_scheduler.MultiStepLR)
    assert sorted(scheduler.milestones) == [2, 4]


def test_embeddings_trainable_when_unfreeze_epoch_is_zero() -> None:
    # Arrange / Act
    module = _module(unfreeze_epoch=0)

    # Assert
    assert module.model.item_embedding.weight.requires_grad


def test_embeddings_frozen_until_unfreeze_epoch() -> None:
    # Arrange
    module = _module(unfreeze_epoch=2)
    frozen_at_start = not module.model.item_embedding.weight.requires_grad

    # Act
    states = []
    for epoch in range(4):
        module.trainer = type("T", (), {"current_epoch": epoch})()  # type: ignore[assignment]
        module.on_train_epoch_start()
        states.append(module.model.item_embedding.weight.requires_grad)

    # Assert
    assert frozen_at_start
    assert states == [False, False, True, True]


def test_hyperparameters_hold_json_friendly_schedule_value() -> None:
    # Arrange / Act
    module = _module(schedule=LearningRateSchedule.PLATEAU)

    # Assert
    assert module.hparams["optimization"]["schedule"] == "plateau"
