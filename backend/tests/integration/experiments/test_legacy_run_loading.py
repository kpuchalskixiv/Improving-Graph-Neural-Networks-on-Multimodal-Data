import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from session_recommendation.data.sessions import SessionSplit
from session_recommendation.experiments.run_config import ModelName
from session_recommendation.experiments.run_loading import load_legacy_wandb_run
from session_recommendation.session_graph.degree_normalized_adjacency import DegreeNormalizedAdjacency
from session_recommendation.session_graph.session_graph_dataset import SessionGraphDataset

pytestmark = pytest.mark.integration

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "legacy"
WANDB_DIR = FIXTURE_DIR / "wandb_runs"
CHECKPOINTS_DIR = FIXTURE_DIR / "checkpoints"
DATASETS_DIR = Path("/datasets")
# short id, model, hybrid
RUNS = [
    ("abc123", ModelName.SRGNN, True),
    ("def456", ModelName.SRGNN, False),
    ("ghi789", ModelName.TAGNN, True),
]


def _fixture_split_and_scores(short_id: str) -> tuple[SessionSplit, torch.Tensor]:
    with np.load(FIXTURE_DIR / "expected.npz") as expected:
        starts = np.concatenate([[0], np.cumsum(expected["session_lengths"])])
        sessions = [expected["clicks"][start:end].tolist() for start, end in zip(starts[:-1], starts[1:], strict=True)]
        split = SessionSplit(sessions=sessions, targets=expected["targets"].tolist())
        return split, torch.from_numpy(expected[f"scores_{short_id}"])


@pytest.mark.parametrize(("short_id", "model_name", "hybrid"), RUNS)
def test_legacy_run_reproduces_the_thesis_scores(short_id: str, model_name: ModelName, hybrid: bool) -> None:
    # Arrange
    split, thesis_scores = _fixture_split_and_scores(short_id)
    batch = SessionGraphDataset(split, DegreeNormalizedAdjacency())[list(range(len(split)))]

    # Act
    run = load_legacy_wandb_run(short_id, WANDB_DIR, CHECKPOINTS_DIR, DATASETS_DIR)
    with torch.no_grad():
        scores = run.model.score(batch)

    # Assert
    assert run.run_id == short_id
    assert run.config.model is model_name
    assert run.config.recommender.hybrid is hybrid
    assert run.config.item_count == 6
    assert not run.model.training
    assert torch.equal(scores, thesis_scores)


def test_legacy_run_is_found_by_its_full_folder_name() -> None:
    # Arrange
    folder_name = next(path.name for path in WANDB_DIR.iterdir() if path.name.endswith("abc123"))

    # Act
    run = load_legacy_wandb_run(folder_name, WANDB_DIR, CHECKPOINTS_DIR, DATASETS_DIR)

    # Assert
    assert run.run_id == "abc123"


def test_legacy_run_with_two_checkpoints_is_rejected(tmp_path: Path) -> None:
    # Arrange
    checkpoints_dir = tmp_path / "checkpoints"
    shutil.copytree(CHECKPOINTS_DIR, checkpoints_dir)
    original = next((checkpoints_dir / "abc123" / "checkpoints").iterdir())
    shutil.copy(original, original.with_name("second.ckpt"))

    # Act / Assert
    with pytest.raises(FileNotFoundError, match="found 2"):
        load_legacy_wandb_run("abc123", WANDB_DIR, checkpoints_dir, DATASETS_DIR)


def test_legacy_gm_gnn_run_is_rejected(tmp_path: Path) -> None:
    # Arrange
    wandb_dir = tmp_path / "wandb_runs"
    shutil.copytree(WANDB_DIR, wandb_dir)
    config_file = next(wandb_dir.glob("*abc123/files/config.yaml"))
    config_file.write_text(config_file.read_text().replace("value: SRGNN", "value: GMGNN"))

    # Act / Assert
    with pytest.raises(ValueError, match="GM-GNN"):
        load_legacy_wandb_run("abc123", wandb_dir, CHECKPOINTS_DIR, DATASETS_DIR)


def test_legacy_run_with_inconsistent_node_count_is_rejected(tmp_path: Path) -> None:
    # Arrange
    checkpoints_dir = tmp_path / "checkpoints"
    shutil.copytree(CHECKPOINTS_DIR, checkpoints_dir)
    checkpoint_file = next((checkpoints_dir / "abc123" / "checkpoints").iterdir())
    checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
    checkpoint["hyper_parameters"]["n_node"] = 7
    torch.save(checkpoint, checkpoint_file)

    # Act / Assert
    with pytest.raises(ValueError, match="n_node=7"):
        load_legacy_wandb_run("abc123", WANDB_DIR, checkpoints_dir, DATASETS_DIR)
