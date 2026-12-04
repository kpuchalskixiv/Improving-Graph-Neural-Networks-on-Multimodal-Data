from pathlib import Path

import numpy as np
import pytest

from session_recommendation.knowledge.categories import cluster_by_category
from session_recommendation.knowledge.gaussian_mixture import GaussianMixtureConfig, cluster_with_gmm
from session_recommendation.knowledge.knowledge_source import KnowledgeSource
from session_recommendation.knowledge.storage import load_knowledge, save_knowledge

SOURCE = KnowledgeSource(dataset="toy", hidden_size=3, source_run_id="run-1")


@pytest.mark.integration
def test_gmm_knowledge_round_trips_with_fitted_mixture(tmp_path: Path) -> None:
    # Arrange
    embeddings = np.random.default_rng(0).normal(size=(20, 3))
    config = GaussianMixtureConfig(cluster_count=2, n_init=1, covariance_type="diag")
    knowledge = cluster_with_gmm(embeddings, config, SOURCE, np.random.default_rng(1))

    # Act
    save_knowledge(knowledge, tmp_path / "gmm")
    loaded = load_knowledge(tmp_path / "gmm")

    # Assert
    np.testing.assert_array_equal(loaded.item_labels, knowledge.item_labels)
    np.testing.assert_array_equal(loaded.cluster_centers, knowledge.cluster_centers)
    assert loaded.metadata == knowledge.metadata
    assert loaded.gaussian_mixture is not None
    np.testing.assert_array_equal(loaded.gaussian_mixture.predict(embeddings), knowledge.item_labels)


@pytest.mark.integration
def test_knowledge_without_mixture_round_trips_without_mixture_file(tmp_path: Path) -> None:
    # Arrange
    embeddings = np.arange(8, dtype=np.float64).reshape(4, 2)
    knowledge = cluster_by_category(embeddings, np.array([0, 1, 1, 2]), SOURCE)

    # Act
    save_knowledge(knowledge, tmp_path / "categories")
    loaded = load_knowledge(tmp_path / "categories")

    # Assert
    np.testing.assert_array_equal(loaded.item_labels, knowledge.item_labels)
    np.testing.assert_array_equal(loaded.cluster_centers, knowledge.cluster_centers)
    assert loaded.metadata == knowledge.metadata
    assert loaded.gaussian_mixture is None
    assert not (tmp_path / "categories" / "gaussian_mixture.pkl").exists()
