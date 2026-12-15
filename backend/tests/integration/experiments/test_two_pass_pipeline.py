import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from session_recommendation.data.sessions import SessionSplit
from session_recommendation.experiments import extract_knowledge, train_baseline, train_enriched
from session_recommendation.experiments.model_building import build_recommender
from session_recommendation.experiments.run_directory import RunDirectory
from session_recommendation.experiments.run_loading import load_run
from session_recommendation.knowledge.storage import load_knowledge
from session_recommendation.session_graph.degree_normalized_adjacency import DegreeNormalizedAdjacency
from session_recommendation.session_graph.session_graph_dataset import SessionGraphDataset

pytestmark = pytest.mark.integration

# Top-20 metrics need at least 20 real items.
ITEM_COUNT = 31
CLUSTER_COUNT = 4


def _random_split(rng: np.random.Generator, session_count: int) -> tuple[list[list[int]], list[int]]:
    sessions = [rng.integers(1, ITEM_COUNT, size=rng.integers(1, 6)).tolist() for _ in range(session_count)]
    targets = rng.integers(1, ITEM_COUNT, size=session_count).tolist()
    targets[0] = ITEM_COUNT - 1
    return sessions, targets


def _write_dataset(dataset_dir: Path) -> SessionSplit:
    rng = np.random.default_rng(7)
    dataset_dir.mkdir()
    train, test = _random_split(rng, 120), _random_split(rng, 30)
    for name, split in (("train", train), ("test", test)):
        with (dataset_dir / f"{name}.txt").open("wb") as split_file:
            pickle.dump(split, split_file)
    return SessionSplit(sessions=test[0], targets=test[1])


def _training_argv(dataset_dir: Path, outputs_dir: Path) -> list[str]:
    return [
        "--dataset", "synthetic", "--dataset-dir", str(dataset_dir), "--outputs-dir", str(outputs_dir),
        "--accelerator", "cpu", "--tracking", "off", "--epochs", "1", "--batch-size", "16",
        "--hidden-size", "8", "--valid-portion", "0.2", "--seed", "3",
    ]  # fmt: skip


def _new_run(outputs_dir: Path, earlier_runs: set[Path]) -> RunDirectory:
    (run_path,) = set((outputs_dir / "runs").iterdir()) - earlier_runs
    return RunDirectory(run_path)


def _checkpoint_scores(run: RunDirectory, test_split: SessionSplit) -> torch.Tensor:
    loaded = load_run(run.path)
    model = build_recommender(
        loaded.config.model, loaded.config.recommender, loaded.config.item_count, generator=torch.Generator()
    )
    state_dict = torch.load(run.best_checkpoint(), map_location="cpu")["state_dict"]
    model.load_state_dict({name.removeprefix("model."): weights for name, weights in state_dict.items()})
    batch = SessionGraphDataset(test_split, DegreeNormalizedAdjacency())[np.arange(len(test_split))]
    with torch.no_grad():
        return model.eval().score(batch)


def test_two_pass_pipeline_writes_runs_and_knowledge_that_load_back(tmp_path: Path) -> None:
    # Arrange
    dataset_dir, outputs_dir = tmp_path / "synthetic", tmp_path / "outputs"
    test_split = _write_dataset(dataset_dir)
    training_argv = _training_argv(dataset_dir, outputs_dir)

    # Act
    train_baseline.main(training_argv)
    baseline = _new_run(outputs_dir, set())
    extract_knowledge.main(
        ["--run", baseline.run_id, "--outputs-dir", str(outputs_dir), "--algorithm", "kmeans",
         "--clusters", str(CLUSTER_COUNT), "--n-init", "1"]
    )  # fmt: skip
    knowledge_dir = outputs_dir / "knowledge" / f"{baseline.run_id}-kmeans-{CLUSTER_COUNT}"
    train_enriched.main(
        [*training_argv, "--enrichment", "cluster-distance", "--knowledge", str(knowledge_dir),
         "--augment-normalize", "--augment-noise-p", "0.5", "--augment-std", "0.01"]
    )  # fmt: skip
    enriched = _new_run(outputs_dir, {baseline.path})
    train_enriched.main([*training_argv, "--enrichment", "item-distance", "--embeddings-run", baseline.run_id])
    item_distance = _new_run(outputs_dir, {baseline.path, enriched.path})
    loaded_baseline = load_run(baseline.path)
    batch = SessionGraphDataset(test_split, DegreeNormalizedAdjacency())[np.arange(len(test_split))]
    with torch.no_grad():
        restored_scores = loaded_baseline.model.score(batch)

    # Assert
    for run in (baseline, enriched, item_distance):
        assert run.config_file.is_file()
        assert run.best_checkpoint().is_file()
    knowledge = load_knowledge(knowledge_dir)
    assert len(knowledge.item_labels) == ITEM_COUNT
    assert knowledge.cluster_count == CLUSTER_COUNT
    assert knowledge.metadata.source_run_id == baseline.run_id
    enriched_config = json.loads(enriched.config_file.read_text())
    assert enriched_config["enrichment"]["kind"] == "cluster-distance"
    assert enriched_config["enrichment"]["source"] == str(knowledge_dir.resolve())
    assert enriched_config["enrichment"]["noise"]["std"] == 0.01
    assert json.loads(item_distance.config_file.read_text())["enrichment"]["kind"] == "item-distance"
    assert json.loads(baseline.config_file.read_text())["enrichment"] is None
    assert loaded_baseline.config.item_count == ITEM_COUNT
    torch.testing.assert_close(restored_scores, _checkpoint_scores(baseline, test_split))
