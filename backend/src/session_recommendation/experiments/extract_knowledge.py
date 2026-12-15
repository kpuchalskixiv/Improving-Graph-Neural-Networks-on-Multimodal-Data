"""Extract item clusters from the item embeddings of a trained run."""

import argparse
import logging
from collections.abc import Sequence
from enum import Enum
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from session_recommendation.data.item_categories import read_item_categories
from session_recommendation.experiments.run_directory import resolve_run_directory
from session_recommendation.experiments.run_loading import LoadedRun, load_run
from session_recommendation.knowledge.categories import cluster_by_category
from session_recommendation.knowledge.gaussian_mixture import GaussianMixtureConfig, cluster_with_gmm
from session_recommendation.knowledge.item_clusters import ItemClusterKnowledge
from session_recommendation.knowledge.kmeans import KMeansConfig, cluster_with_kmeans
from session_recommendation.knowledge.knowledge_source import KnowledgeSource
from session_recommendation.knowledge.storage import save_knowledge
from session_recommendation.paths import OUTPUTS_DIR

logger = logging.getLogger(__name__)

_KNOWLEDGE_DIR = "knowledge"
_CATEGORIES_FILE = "items.csv"


class ClusteringAlgorithm(Enum):
    GMM = "gmm"
    KMEANS = "kmeans"
    CATEGORY = "category"


def parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="run id or run directory whose item embeddings are clustered")
    parser.add_argument("--algorithm", required=True, choices=[algorithm.value for algorithm in ClusteringAlgorithm])
    parser.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--clusters", type=int, default=16, help="number of clusters, for gmm and kmeans")
    parser.add_argument("--n-init", type=int, help="number of initializations; defaults to 2 for gmm, 8 for kmeans")
    parser.add_argument("--init-params", default="k-means++", help="how centers are initialized, for gmm and kmeans")
    parser.add_argument("--covariance-type", default="full", help="covariance type, for gmm")
    parser.add_argument("--tol", type=float, default=1e-3, help="convergence threshold, for gmm")
    parser.add_argument(
        "--categories", type=Path, help="items.csv with item_number and category columns; defaults to the run's dataset"
    )
    arguments = parser.parse_args(argv)
    if (
        arguments.categories is not None
        and ClusteringAlgorithm(arguments.algorithm) is not ClusteringAlgorithm.CATEGORY
    ):
        parser.error("--categories applies only to --algorithm category")
    return arguments


def gaussian_mixture_config(arguments: argparse.Namespace) -> GaussianMixtureConfig:
    return GaussianMixtureConfig(
        cluster_count=arguments.clusters,
        init_params=arguments.init_params,
        covariance_type=arguments.covariance_type,
        tol=arguments.tol,
        **_n_init_if_given(arguments),
    )


def kmeans_config(arguments: argparse.Namespace) -> KMeansConfig:
    return KMeansConfig(
        cluster_count=arguments.clusters, init_params=arguments.init_params, **_n_init_if_given(arguments)
    )


def _n_init_if_given(arguments: argparse.Namespace) -> dict[str, int]:
    return {} if arguments.n_init is None else {"n_init": arguments.n_init}


def knowledge_directory_name(source_run_id: str, algorithm: ClusteringAlgorithm, cluster_count: int) -> str:
    if algorithm is ClusteringAlgorithm.CATEGORY:
        return f"{source_run_id}-{algorithm.value}"
    return f"{source_run_id}-{algorithm.value}-{cluster_count}"


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    arguments = parse_arguments(argv)
    algorithm = ClusteringAlgorithm(arguments.algorithm)
    run = load_run(resolve_run_directory(arguments.run, arguments.outputs_dir).path)
    knowledge = _cluster_items(arguments, algorithm, run, np.random.default_rng(arguments.seed))
    directory_name = knowledge_directory_name(run.run_id, algorithm, knowledge.cluster_count)
    directory = arguments.outputs_dir / _KNOWLEDGE_DIR / directory_name
    directory.mkdir(parents=True)
    save_knowledge(knowledge, directory)
    logger.info("Saved %d %s clusters of run %s to %s", knowledge.cluster_count, algorithm.value, run.run_id, directory)


def _cluster_items(
    arguments: argparse.Namespace, algorithm: ClusteringAlgorithm, run: LoadedRun, rng: np.random.Generator
) -> ItemClusterKnowledge:
    item_embeddings: NDArray[np.floating] = run.model.item_embeddings().detach().numpy()
    source = KnowledgeSource(
        dataset=run.config.data.dataset, hidden_size=run.config.recommender.hidden_size, source_run_id=run.run_id
    )
    match algorithm:
        case ClusteringAlgorithm.GMM:
            return cluster_with_gmm(item_embeddings, gaussian_mixture_config(arguments), source, rng)
        case ClusteringAlgorithm.KMEANS:
            return cluster_with_kmeans(item_embeddings, kmeans_config(arguments), source, rng)
        case ClusteringAlgorithm.CATEGORY:
            categories_path = arguments.categories or run.config.data.dataset_dir / _CATEGORIES_FILE
            item_categories = read_item_categories(categories_path, run.model.item_count)
            return cluster_by_category(item_embeddings, item_categories, source)


if __name__ == "__main__":
    main()
