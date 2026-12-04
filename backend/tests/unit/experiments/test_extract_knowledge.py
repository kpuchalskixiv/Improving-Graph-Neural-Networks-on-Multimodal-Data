import pytest

from session_recommendation.experiments.extract_knowledge import (
    ClusteringAlgorithm,
    gaussian_mixture_config,
    kmeans_config,
    knowledge_directory_name,
    parse_arguments,
)
from session_recommendation.knowledge.gaussian_mixture import GaussianMixtureConfig
from session_recommendation.knowledge.kmeans import KMeansConfig


def test_clustering_defaults_are_the_thesis_defaults_per_algorithm() -> None:
    # Arrange
    gmm_arguments = parse_arguments(["--run", "abc", "--algorithm", "gmm"])
    kmeans_arguments = parse_arguments(["--run", "abc", "--algorithm", "kmeans"])

    # Act
    gmm = gaussian_mixture_config(gmm_arguments)
    kmeans = kmeans_config(kmeans_arguments)

    # Assert
    assert gmm == GaussianMixtureConfig(
        cluster_count=16, n_init=2, init_params="k-means++", covariance_type="full", tol=1e-3
    )
    assert kmeans == KMeansConfig(cluster_count=16, n_init=8, init_params="k-means++")


def test_clustering_flags_map_onto_the_configs() -> None:
    # Arrange
    argv = ["--run", "abc", "--clusters", "4", "--n-init", "1", "--init-params", "random"]
    gmm_arguments = parse_arguments([*argv, "--algorithm", "gmm", "--covariance-type", "diag", "--tol", "0.1"])
    kmeans_arguments = parse_arguments([*argv, "--algorithm", "kmeans"])

    # Act
    gmm = gaussian_mixture_config(gmm_arguments)
    kmeans = kmeans_config(kmeans_arguments)

    # Assert
    assert gmm == GaussianMixtureConfig(
        cluster_count=4, n_init=1, init_params="random", covariance_type="diag", tol=0.1
    )
    assert kmeans == KMeansConfig(cluster_count=4, n_init=1, init_params="random")


@pytest.mark.parametrize(
    ("algorithm", "name"),
    [
        (ClusteringAlgorithm.GMM, "abc-gmm-16"),
        (ClusteringAlgorithm.KMEANS, "abc-kmeans-16"),
        (ClusteringAlgorithm.CATEGORY, "abc-category"),
    ],
)
def test_knowledge_directory_names_the_run_algorithm_and_clusters(algorithm: ClusteringAlgorithm, name: str) -> None:
    # Arrange
    source_run_id = "abc"

    # Act
    directory_name = knowledge_directory_name(source_run_id, algorithm, cluster_count=16)

    # Assert
    assert directory_name == name


def test_categories_file_is_rejected_for_embedding_clusters() -> None:
    # Arrange
    argv = ["--run", "abc", "--algorithm", "kmeans", "--categories", "items.csv"]

    # Act
    with pytest.raises(SystemExit) as exit_info:
        parse_arguments(argv)

    # Assert
    assert exit_info.value.code == 2
