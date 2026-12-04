from pathlib import Path

from pytorch_lightning.callbacks import ModelCheckpoint

from session_recommendation.training.trainer import TrainerConfig, build_trainer


def test_build_trainer_wires_early_stopping_and_checkpoint() -> None:
    # Arrange
    config = TrainerConfig(max_epochs=3, patience=5, checkpoint_dir=Path("/outputs/checkpoints"))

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
