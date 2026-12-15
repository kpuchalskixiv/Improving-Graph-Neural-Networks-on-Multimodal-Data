"""Translation of runs trained by the thesis code into the new configuration and parameter names.

The thesis stored a run's arguments in W&B's `config.yaml` and its weights in a Lightning checkpoint whose
`state_dict` keys are `model.<thesis parameter name>`. Augmentation settings are not translated: a legacy run
loads as a model, so `TrainingRunConfig.enrichment` is None.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from session_recommendation.experiments.run_config import DataConfig, ModelName, TrainingRunConfig
from session_recommendation.models.config import RecommenderConfig
from session_recommendation.models.weight_init import WeightInit
from session_recommendation.training.module import LearningRateSchedule, OptimizationConfig

_STATE_DICT_PREFIX = "model."
_TAGNN_NAME = "TAGNN"
_GM_GNN_NAME = "GMGNN"
_UNUSED_PARAMETER_PREFIX = "gnn.linear_edge_f."
_HYBRID_PARAMETER_PREFIX = "linear_transform."

# Defaults of the thesis `fake_parser`, which the thesis loader applied to keys a run did not record.
_THESIS_DEFAULTS: dict[str, Any] = {
    "dataset": "yoochoose1_64",
    "batchSize": 128,
    "hiddenSize": 128,
    "epoch": 30,
    "lr": 1e-3,
    "lr_dc": 0.1,
    "lr_dc_step": 3,
    "lr_scheduler": "step",
    "lr_milestones": (2, 5, 8),
    "l2": 1e-5,
    "step": 1,
    "patience": 6,
    "nonhybrid": False,
    "valid_portion": 0.1,
    "unfreeze_epoch": 1,
    "weight_init": "uniform",
}

# The thesis spelled the plateau scheduler "plateu".
_SCHEDULE_BY_THESIS_NAME = {
    "plateu": LearningRateSchedule.PLATEAU,
    "plateau": LearningRateSchedule.PLATEAU,
    "step": LearningRateSchedule.STEP,
    "multistep": LearningRateSchedule.MULTISTEP,
}

THESIS_PARAMETER_TO_NEW = {
    "embedding.weight": "item_embedding.weight",
    "gnn.w_ih": "graph_cell.input_gate_weight",
    "gnn.w_hh": "graph_cell.hidden_gate_weight",
    "gnn.b_ih": "graph_cell.input_gate_bias",
    "gnn.b_hh": "graph_cell.hidden_gate_bias",
    "gnn.b_iah": "graph_cell.incoming_bias",
    "gnn.b_oah": "graph_cell.outgoing_bias",
    "gnn.linear_edge_in.weight": "graph_cell.incoming_projection.weight",
    "gnn.linear_edge_in.bias": "graph_cell.incoming_projection.bias",
    "gnn.linear_edge_out.weight": "graph_cell.outgoing_projection.weight",
    "gnn.linear_edge_out.bias": "graph_cell.outgoing_projection.bias",
    "linear_one.weight": "readout.last_click_projection.weight",
    "linear_one.bias": "readout.last_click_projection.bias",
    "linear_two.weight": "readout.click_projection.weight",
    "linear_two.bias": "readout.click_projection.bias",
    "linear_three.weight": "readout.attention_logit.weight",
    "linear_transform.weight": "hybrid_transform.weight",
    "linear_transform.bias": "hybrid_transform.bias",
    "linear_t.weight": "target_projection.weight",
}


def legacy_model_name(thesis_config: Mapping[str, Any]) -> ModelName:
    """The model a run trained; GM-GNN runs are not part of the core."""
    name = thesis_config.get("name")
    if name == _GM_GNN_NAME:
        raise ValueError("GM-GNN runs cannot be loaded by the core; use the legacy GM-GNN package")
    return ModelName.TAGNN if name == _TAGNN_NAME else ModelName.SRGNN


def translate_run_config(thesis_config: Mapping[str, Any], item_count: int, datasets_dir: Path) -> TrainingRunConfig:
    """`thesis_config` maps each thesis argument name to its plain value; unknown keys are ignored.

    The run's dataset is looked up in `datasets_dir`.
    """
    values = {**_THESIS_DEFAULTS, **{key: thesis_config[key] for key in _THESIS_DEFAULTS if key in thesis_config}}
    schedule_name = values["lr_scheduler"]
    if schedule_name not in _SCHEDULE_BY_THESIS_NAME:
        raise ValueError(f"unknown learning rate scheduler {schedule_name!r}")
    return TrainingRunConfig(
        model=legacy_model_name(thesis_config),
        recommender=RecommenderConfig(
            hidden_size=values["hiddenSize"],
            propagation_steps=values["step"],
            hybrid=not values["nonhybrid"],
            weight_init=WeightInit(values["weight_init"]),
        ),
        item_count=item_count,
        data=DataConfig(
            dataset=values["dataset"],
            dataset_dir=datasets_dir / values["dataset"],
            batch_size=values["batchSize"],
            validation_portion=values["valid_portion"],
        ),
        optimization=OptimizationConfig(
            learning_rate=values["lr"],
            weight_decay=values["l2"],
            schedule=_SCHEDULE_BY_THESIS_NAME[schedule_name],
            decay_factor=values["lr_dc"],
            decay_step=values["lr_dc_step"],
            milestones=tuple(values["lr_milestones"]),
            unfreeze_epoch=values["unfreeze_epoch"],
        ),
        max_epochs=values["epoch"],
        patience=values["patience"],
        seed=0,
        tracking=None,
        enrichment=None,
    )


def translate_state_dict(thesis_state_dict: Mapping[str, torch.Tensor], hybrid: bool) -> dict[str, torch.Tensor]:
    """Rename a thesis Lightning `state_dict` to the parameters of the new model.

    Drops `gnn.linear_edge_f.*`, which the thesis never used, and for a non-hybrid model `linear_transform.*`,
    which the new model does not build.
    """
    translated: dict[str, torch.Tensor] = {}
    for key, tensor in thesis_state_dict.items():
        if not key.startswith(_STATE_DICT_PREFIX):
            raise ValueError(f"unexpected checkpoint key {key!r}: thesis weights are stored under 'model.'")
        thesis_name = key.removeprefix(_STATE_DICT_PREFIX)
        if thesis_name.startswith(_UNUSED_PARAMETER_PREFIX):
            continue
        if thesis_name.startswith(_HYBRID_PARAMETER_PREFIX) and not hybrid:
            continue
        if thesis_name not in THESIS_PARAMETER_TO_NEW:
            raise ValueError(f"unknown thesis parameter {thesis_name!r}")
        translated[THESIS_PARAMETER_TO_NEW[thesis_name]] = tensor
    return translated
