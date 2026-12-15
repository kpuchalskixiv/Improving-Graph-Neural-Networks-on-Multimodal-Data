import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

from session_recommendation.experiments.legacy_run_translation import (
    legacy_model_name,
    translate_run_config,
    translate_state_dict,
)
from session_recommendation.experiments.model_building import build_recommender
from session_recommendation.experiments.run_config import TrainingRunConfig, run_config_from_json
from session_recommendation.experiments.run_directory import RunDirectory
from session_recommendation.models.protocol import SessionRecommender
from session_recommendation.training.module import SessionRecommenderModule

_GM_GNN_EXPERIMENT = "gm_gnn"


@dataclass(frozen=True, slots=True, eq=False)
class LoadedRun:
    run_id: str
    config: TrainingRunConfig
    model: SessionRecommender


def load_run(run_dir: Path) -> LoadedRun:
    """Restore a run written by the training entry points, on the CPU and in eval mode.

    The model gets the weights of the run's best checkpoint. GM-GNN runs raise ValueError, because their
    config alone cannot rebuild the model.
    """
    run_directory = RunDirectory(run_dir)
    if run_directory.legacy_file.is_file():
        reject_gm_gnn_run(json.loads(run_directory.legacy_file.read_text()), run_dir)
    config = run_config_from_json(json.loads(run_directory.config_file.read_text()))
    # The generator only seeds the initial weights, which the checkpoint replaces.
    model = build_recommender(config.model, config.recommender, config.item_count, generator=torch.Generator())
    module = SessionRecommenderModule.load_from_checkpoint(
        run_directory.best_checkpoint(), map_location="cpu", model=model, optimization=config.optimization
    )
    return LoadedRun(run_id=run_directory.run_id, config=config, model=module.model.eval())


def reject_gm_gnn_run(legacy: Mapping[str, Any], run_dir: Path) -> None:
    """Raise ValueError when the contents of a run's `legacy.json` mark a GM-GNN run."""
    if legacy.get("experiment") == _GM_GNN_EXPERIMENT:
        raise ValueError(f"{run_dir} is a legacy GM-GNN run; load it with session_recommendation.legacy.gm_gnn")


def load_legacy_wandb_run(run_id: str, wandb_dir: Path, checkpoints_dir: Path, datasets_dir: Path) -> LoadedRun:
    """Restore a run trained by the thesis code, on the CPU and in eval mode.

    `run_id` is a W&B run folder name or the short id inside it. The configuration is read from
    `<wandb_dir>/<run folder>/files/config.yaml` and the weights from the only file in
    `<checkpoints_dir>/<short id>/checkpoints/`. The run's dataset is looked up in `datasets_dir`.
    GM-GNN runs raise ValueError.
    """
    short_id = run_id.split("-")[-1]
    folder = wandb_dir / select_run_folder_name(run_id, [path.name for path in wandb_dir.iterdir() if path.is_dir()])
    thesis_config = _read_thesis_config(folder / "files" / "config.yaml")
    model_name = legacy_model_name(thesis_config)
    checkpoint = _load_single_checkpoint(checkpoints_dir / short_id / "checkpoints")
    item_count = _checkpoint_item_count(checkpoint)
    config = translate_run_config(thesis_config, item_count, datasets_dir)
    model = build_recommender(model_name, config.recommender, item_count, generator=torch.Generator())
    thesis_state_dict = checkpoint["state_dict"]
    model.load_state_dict(translate_state_dict(thesis_state_dict, config.recommender.hybrid), strict=True)
    return LoadedRun(run_id=short_id, config=config, model=model.eval())


def select_run_folder_name(run_id: str, folder_names: Sequence[str]) -> str:
    """The one W&B run folder `run_id` names: an exact folder name, or the only name containing it."""
    if run_id in folder_names:
        return run_id
    matches = sorted(name for name in folder_names if run_id in name)
    if not matches:
        raise FileNotFoundError(f"no W&B run folder matches {run_id!r}")
    if len(matches) > 1:
        raise ValueError(f"{run_id!r} matches several W&B run folders: {', '.join(matches)}")
    return matches[0]


def _read_thesis_config(config_file: Path) -> dict[str, Any]:
    """W&B stores each argument as `{"value": ...}`; keys without that shape, such as `_wandb`, are skipped."""
    stored = yaml.safe_load(config_file.read_text())
    return {key: entry["value"] for key, entry in stored.items() if isinstance(entry, dict) and "value" in entry}


def _load_single_checkpoint(checkpoints_dir: Path) -> dict[str, Any]:
    files = sorted(path for path in checkpoints_dir.iterdir() if path.is_file())
    if len(files) != 1:
        raise FileNotFoundError(f"expected one checkpoint in {checkpoints_dir}, found {len(files)}")
    # The checkpoint holds Lightning's AttributeDict hyperparameters next to plain tensors, which the
    # weights-only unpickler does not allow; it needs none of the thesis classes.
    return torch.load(files[0], map_location="cpu", weights_only=False)


def _checkpoint_item_count(checkpoint: Mapping[str, Any]) -> int:
    item_count = int(checkpoint["state_dict"]["model.embedding.weight"].shape[0])
    recorded_count = checkpoint.get("hyper_parameters", {}).get("n_node")
    if recorded_count is not None and recorded_count != item_count:
        raise ValueError(f"checkpoint records n_node={recorded_count} but embeds {item_count} items")
    return item_count
