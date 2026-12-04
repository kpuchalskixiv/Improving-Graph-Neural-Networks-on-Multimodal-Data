import pytest
import pytorch_lightning as pl
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from session_recommendation.models.protocol import SessionRecommender
from session_recommendation.session_graph.batch import SessionGraphBatch
from session_recommendation.training.module import OptimizationConfig, SessionRecommenderModule

ITEM_COUNT = 31


class _FakeRecommender(SessionRecommender):
    def __init__(self) -> None:
        super().__init__()
        self.item_count = ITEM_COUNT
        self.item_embedding = nn.Embedding(ITEM_COUNT, 4, padding_idx=0)
        self.output = nn.Linear(4, ITEM_COUNT - 1)

    def session_embeddings(self, batch: SessionGraphBatch) -> torch.Tensor:
        return self.item_embedding(batch.items).mean(dim=1)

    def score(self, batch: SessionGraphBatch) -> torch.Tensor:
        return self.output(self.session_embeddings(batch))


class _SyntheticBatches(Dataset[SessionGraphBatch]):
    def __init__(self, batch_count: int) -> None:
        self.batch_count = batch_count

    def __len__(self) -> int:
        return self.batch_count

    def __getitem__(self, index: int) -> SessionGraphBatch:
        generator = torch.Generator().manual_seed(index)
        batch_size, nodes, clicks = 4, 3, 3
        return SessionGraphBatch(
            items=torch.randint(0, ITEM_COUNT, (batch_size, nodes), generator=generator),
            adjacency=torch.rand(batch_size, nodes, 2 * nodes, generator=generator),
            alias_indices=torch.randint(0, nodes, (batch_size, clicks), generator=generator),
            mask=torch.ones(batch_size, clicks, dtype=torch.bool),
            targets=torch.randint(1, ITEM_COUNT, (batch_size,), generator=generator),
        )


@pytest.mark.integration
def test_fit_logs_validation_metrics_and_unfreezes_embeddings() -> None:
    # Arrange
    module = SessionRecommenderModule(_FakeRecommender(), OptimizationConfig(unfreeze_epoch=1))
    loader = DataLoader(_SyntheticBatches(3), batch_size=None)
    trainer = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )

    # Act
    trainer.fit(module, loader, loader)

    # Assert
    for name in ("train_loss", "val_loss", "val_hit", "val_mrr"):
        assert name in trainer.callback_metrics
    assert module.model.item_embedding.weight.requires_grad
