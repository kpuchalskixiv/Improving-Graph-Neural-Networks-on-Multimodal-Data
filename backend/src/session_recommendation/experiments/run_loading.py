import json
from dataclasses import dataclass
from pathlib import Path

import torch

from session_recommendation.experiments.model_building import build_recommender
from session_recommendation.experiments.run_config import TrainingRunConfig, run_config_from_json
from session_recommendation.experiments.run_directory import RunDirectory
from session_recommendation.models.protocol import SessionRecommender
from session_recommendation.training.module import SessionRecommenderModule


@dataclass(frozen=True, slots=True, eq=False)
class LoadedRun:
    run_id: str
    config: TrainingRunConfig
    model: SessionRecommender


def load_run(run_dir: Path) -> LoadedRun:
    """Restore a run written by the training entry points, on the CPU and in eval mode.

    The model gets the weights of the run's best checkpoint.
    """
    run_directory = RunDirectory(run_dir)
    config = run_config_from_json(json.loads(run_directory.config_file.read_text()))
    # The generator only seeds the initial weights, which the checkpoint replaces.
    model = build_recommender(config.model, config.recommender, config.item_count, generator=torch.Generator())
    module = SessionRecommenderModule.load_from_checkpoint(
        run_directory.best_checkpoint(), map_location="cpu", model=model, optimization=config.optimization
    )
    return LoadedRun(run_id=run_directory.run_id, config=config, model=module.model.eval())
