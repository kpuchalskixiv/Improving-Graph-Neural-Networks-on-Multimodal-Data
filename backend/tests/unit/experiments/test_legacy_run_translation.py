from pathlib import Path

import pytest
import torch

from session_recommendation.experiments.legacy_run_translation import (
    translate_run_config,
    translate_state_dict,
)
from session_recommendation.experiments.run_config import ModelName
from session_recommendation.models.weight_init import WeightInit
from session_recommendation.training.module import LearningRateSchedule

DATASETS_DIR = Path("/datasets")
THESIS_CONFIG = {
    "name": "TAGNN",
    "dataset": "diginetica",
    "hiddenSize": 4,
    "batchSize": 32,
    "epoch": 12,
    "lr": 0.01,
    "lr_dc": 0.5,
    "lr_dc_step": 2,
    "lr_scheduler": "plateu",
    "lr_milestones": [3, 6],
    "l2": 0.001,
    "step": 2,
    "patience": 5,
    "nonhybrid": True,
    "valid_portion": 0.2,
    "unfreeze_epoch": 3,
    "weight_init": "xavier_normal",
    "augment_matrix": True,
    "gmm_tol": 0.1,
}


def test_run_config_translation_maps_thesis_names_to_new_parts() -> None:
    # Arrange
    item_count = 9

    # Act
    config = translate_run_config(THESIS_CONFIG, item_count, DATASETS_DIR)

    # Assert
    assert config.model is ModelName.TAGNN
    assert config.item_count == item_count
    assert config.recommender.hidden_size == 4
    assert config.recommender.propagation_steps == 2
    assert not config.recommender.hybrid
    assert config.recommender.weight_init is WeightInit.XAVIER_NORMAL
    assert config.data.dataset == "diginetica"
    assert config.data.dataset_dir == DATASETS_DIR / "diginetica"
    assert config.data.batch_size == 32
    assert config.data.validation_portion == 0.2
    assert config.optimization.learning_rate == 0.01
    assert config.optimization.weight_decay == 0.001
    assert config.optimization.schedule is LearningRateSchedule.PLATEAU
    assert config.optimization.decay_factor == 0.5
    assert config.optimization.decay_step == 2
    assert config.optimization.milestones == (3, 6)
    assert config.optimization.unfreeze_epoch == 3
    assert (config.max_epochs, config.patience) == (12, 5)
    assert config.enrichment is None
    assert config.tracking is None


def test_run_config_translation_applies_thesis_defaults_to_missing_keys() -> None:
    # Arrange
    thesis_config = {"hiddenSize": 4}

    # Act
    config = translate_run_config(thesis_config, 6, DATASETS_DIR)

    # Assert
    assert config.model is ModelName.SRGNN
    assert config.recommender.hybrid
    assert config.optimization.schedule is LearningRateSchedule.STEP
    assert config.recommender.weight_init is WeightInit.UNIFORM
    assert config.data.batch_size == 128


def test_run_config_translation_rejects_gm_gnn_runs() -> None:
    # Arrange
    thesis_config = {**THESIS_CONFIG, "name": "GMGNN"}

    # Act / Assert
    with pytest.raises(ValueError, match="GM-GNN"):
        translate_run_config(thesis_config, 6, DATASETS_DIR)


def test_run_config_translation_rejects_unknown_scheduler() -> None:
    # Arrange
    thesis_config = {**THESIS_CONFIG, "lr_scheduler": "cosine"}

    # Act / Assert
    with pytest.raises(ValueError, match="cosine"):
        translate_run_config(thesis_config, 6, DATASETS_DIR)


def _thesis_state_dict() -> dict[str, torch.Tensor]:
    return {
        "model.embedding.weight": torch.zeros(1),
        "model.gnn.w_ih": torch.ones(1),
        "model.gnn.linear_edge_in.bias": torch.full((1,), 2.0),
        "model.gnn.linear_edge_f.weight": torch.full((1,), 3.0),
        "model.linear_three.weight": torch.full((1,), 4.0),
        "model.linear_transform.weight": torch.full((1,), 5.0),
        "model.linear_t.weight": torch.full((1,), 6.0),
    }


def test_state_dict_translation_renames_parameters_and_drops_unused_edge_projection() -> None:
    # Arrange
    thesis_state_dict = _thesis_state_dict()

    # Act
    translated = translate_state_dict(thesis_state_dict, hybrid=True)

    # Assert
    assert set(translated) == {
        "item_embedding.weight",
        "graph_cell.input_gate_weight",
        "graph_cell.incoming_projection.bias",
        "readout.attention_logit.weight",
        "hybrid_transform.weight",
        "target_projection.weight",
    }
    assert translated["graph_cell.incoming_projection.bias"].item() == 2.0
    assert translated["hybrid_transform.weight"].item() == 5.0


def test_state_dict_translation_drops_hybrid_transform_of_non_hybrid_model() -> None:
    # Arrange
    thesis_state_dict = _thesis_state_dict()

    # Act
    translated = translate_state_dict(thesis_state_dict, hybrid=False)

    # Assert
    assert "hybrid_transform.weight" not in translated
    assert "readout.attention_logit.weight" in translated


def test_state_dict_translation_rejects_unknown_parameters() -> None:
    # Arrange
    thesis_state_dict = {"model.gnn.mystery": torch.zeros(1)}

    # Act / Assert
    with pytest.raises(ValueError, match="gnn.mystery"):
        translate_state_dict(thesis_state_dict, hybrid=True)


def test_state_dict_translation_rejects_keys_outside_the_model() -> None:
    # Arrange
    thesis_state_dict = {"loss_function.weight": torch.zeros(1)}

    # Act / Assert
    with pytest.raises(ValueError, match="loss_function.weight"):
        translate_state_dict(thesis_state_dict, hybrid=True)
