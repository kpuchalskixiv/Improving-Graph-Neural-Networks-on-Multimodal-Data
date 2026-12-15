import json
from pathlib import Path

import torch

from session_recommendation.experiments.run_config import run_config_from_json
from session_recommendation.experiments.run_directory import RunDirectory
from session_recommendation.experiments.run_loading import LoadedRun
from session_recommendation.knowledge.storage import load_knowledge
from session_recommendation.legacy.gm_gnn.model import GMGNN
from session_recommendation.training.module import SessionRecommenderModule

_EXPERIMENT = "gm_gnn"


def write_legacy_file(run_directory: RunDirectory, knowledge_dir: Path) -> None:
    """Record next to `config.json` which knowledge directory holds the run's mixture."""
    run_directory.legacy_file.write_text(
        json.dumps({"experiment": _EXPERIMENT, "knowledge": str(knowledge_dir)}, indent=2)
    )


def load_gm_gnn_run(run_dir: Path) -> LoadedRun:
    """Restore a run trained by `session_recommendation.legacy.gm_gnn`, on the CPU and in eval mode.

    The mixture is not in the checkpoint: it is loaded from the knowledge directory the run recorded.
    """
    run_directory = RunDirectory(run_dir)
    legacy = json.loads(run_directory.legacy_file.read_text())
    if legacy.get("experiment") != _EXPERIMENT:
        raise ValueError(f"{run_dir} is not a GM-GNN run")
    mixture = load_knowledge(Path(legacy["knowledge"])).gaussian_mixture
    if mixture is None:
        raise ValueError(f"{legacy['knowledge']} holds no mixture")
    config = run_config_from_json(json.loads(run_directory.config_file.read_text()))
    # The generator only seeds the initial weights, which the checkpoint replaces.
    model = GMGNN(config.recommender, config.item_count, mixture, generator=torch.Generator())
    module = SessionRecommenderModule.load_from_checkpoint(
        run_directory.best_checkpoint(), map_location="cpu", model=model, optimization=config.optimization
    )
    return LoadedRun(run_id=run_directory.run_id, config=config, model=module.model.eval())
