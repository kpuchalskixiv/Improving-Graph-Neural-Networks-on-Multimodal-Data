import numpy as np
import pytest

from session_recommendation.knowledge.categories import cluster_by_category
from session_recommendation.knowledge.gaussian_mixture import GaussianMixtureConfig, cluster_with_gmm
from session_recommendation.knowledge.kmeans import KMeansConfig, cluster_with_kmeans
from session_recommendation.knowledge.knowledge_source import KnowledgeSource

SOURCE = KnowledgeSource(dataset="toy", hidden_size=4, source_run_id="run-1")
CLUSTER_COUNT = 3
ITEM_COUNT = 31
HIDDEN_SIZE = 4


@pytest.fixture
def item_embeddings() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.normal(size=(ITEM_COUNT, HIDDEN_SIZE))


def _cluster_with_gmm(embeddings: np.ndarray, seed: int):
    config = GaussianMixtureConfig(cluster_count=CLUSTER_COUNT, n_init=1, covariance_type="diag")
    return cluster_with_gmm(embeddings, config, SOURCE, np.random.default_rng(seed))


def _cluster_with_kmeans(embeddings: np.ndarray, seed: int):
    config = KMeansConfig(cluster_count=CLUSTER_COUNT, n_init=2)
    return cluster_with_kmeans(embeddings, config, SOURCE, np.random.default_rng(seed))


@pytest.mark.parametrize("cluster", [_cluster_with_gmm, _cluster_with_kmeans])
def test_embedding_clustering_labels_and_centers_have_expected_shape(cluster, item_embeddings: np.ndarray) -> None:
    # Arrange / Act
    knowledge = cluster(item_embeddings, 1)

    # Assert
    assert knowledge.item_labels.shape == (ITEM_COUNT,)
    assert knowledge.item_labels.min() >= 0
    assert knowledge.item_labels.max() < CLUSTER_COUNT
    assert knowledge.cluster_centers.shape == (CLUSTER_COUNT, HIDDEN_SIZE)
    assert knowledge.metadata.source_run_id == "run-1"


@pytest.mark.parametrize("cluster", [_cluster_with_gmm, _cluster_with_kmeans])
def test_embedding_clustering_is_repeatable_under_same_seed(cluster, item_embeddings: np.ndarray) -> None:
    # Arrange / Act
    first = cluster(item_embeddings, 7)
    second = cluster(item_embeddings, 7)

    # Assert
    np.testing.assert_array_equal(first.item_labels, second.item_labels)
    np.testing.assert_allclose(first.cluster_centers, second.cluster_centers)


def test_gmm_knowledge_keeps_fitted_mixture(item_embeddings: np.ndarray) -> None:
    # Arrange / Act
    knowledge = _cluster_with_gmm(item_embeddings, 1)

    # Assert
    assert knowledge.gaussian_mixture is not None
    np.testing.assert_array_equal(np.asarray(knowledge.gaussian_mixture.means_), knowledge.cluster_centers)


def test_kmeans_knowledge_has_no_mixture(item_embeddings: np.ndarray) -> None:
    # Arrange / Act
    knowledge = _cluster_with_kmeans(item_embeddings, 1)

    # Assert
    assert knowledge.gaussian_mixture is None


def test_category_centers_equal_per_category_mean_embeddings() -> None:
    # Arrange
    embeddings = np.array([[9.0, 9.0], [1.0, 0.0], [3.0, 2.0], [10.0, 10.0], [5.0, 5.0]])
    categories = np.array([0, 7, 7, 3, 7])

    # Act
    knowledge = cluster_by_category(embeddings, categories, SOURCE)

    # Assert
    np.testing.assert_array_equal(knowledge.item_labels, [0, 1, 1, 0, 1])
    np.testing.assert_allclose(knowledge.cluster_centers, [[10.0, 10.0], [3.0, 7 / 3]])


def test_category_clustering_gives_padding_label_zero_and_excludes_it_from_centers() -> None:
    # Arrange
    embeddings = np.array([[100.0], [1.0], [3.0]])
    categories = np.array([5, 2, 4])

    # Act
    knowledge = cluster_by_category(embeddings, categories, SOURCE)

    # Assert
    assert knowledge.item_labels[0] == 0
    np.testing.assert_array_equal(knowledge.item_labels[1:], [0, 1])
    np.testing.assert_allclose(knowledge.cluster_centers, [[1.0], [3.0]])


def test_category_clustering_rejects_mismatched_lengths() -> None:
    # Arrange
    embeddings = np.zeros((3, 2))
    categories = np.array([0, 1])

    # Act / Assert
    with pytest.raises(ValueError, match="item_categories"):
        cluster_by_category(embeddings, categories, SOURCE)
