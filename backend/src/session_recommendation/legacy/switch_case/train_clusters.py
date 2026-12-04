"""Switch case: one model per cluster of training sessions, clustered by a GMM over a base run's session embeddings.

Each cluster model is tested on the global test split, not on its cluster's own test sessions,
because the thesis never tested per cluster.
"""

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from session_recommendation.data.sessions import SessionSplit
from session_recommendation.data.split_loading import SplitName, load_split
from session_recommendation.data.validation import split_validation
from session_recommendation.experiments.model_building import build_recommender
from session_recommendation.experiments.run_config import TrainingRunConfig
from session_recommendation.experiments.run_directory import resolve_run_directory
from session_recommendation.experiments.run_loading import load_run
from session_recommendation.experiments.training_arguments import (
    add_training_arguments,
    parse_training_arguments,
    training_run_config,
)
from session_recommendation.experiments.training_run import (
    SeededGenerators,
    TrainingSplits,
    load_training_splits,
    seeded_generators,
    session_loader,
    train_and_test,
)
from session_recommendation.legacy.switch_case.session_gmm import (
    compute_session_embeddings,
    fit_session_gmm,
    split_by_cluster,
)
from session_recommendation.models.protocol import SessionRecommender
from session_recommendation.session_graph.degree_normalized_adjacency import DegreeNormalizedAdjacency

logger = logging.getLogger(__name__)

_LEGACY_FILE = "legacy.json"


def parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser)
    parser.add_argument("--run", required=True, help="base run id or run directory the sessions are embedded with")
    parser.add_argument("--gmm-clusters", type=int, required=True, help="number of session clusters")
    parser.add_argument(
        "--finetune",
        action="store_true",
        help=(
            "start each cluster from the base run's weights; the thesis fine-tune also used "
            "--lr 1e-3 --unfreeze-epoch 1, so pass those flags to reproduce it"
        ),
    )
    parser.add_argument("--embedding-device", default="cpu", help="device that embeds the training sessions")
    # The thesis held out less data and decayed the rate sooner, as each cluster has far fewer sessions.
    parser.set_defaults(valid_portion=0.1, lr_dc_step=2)
    return parse_training_arguments(parser, argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    arguments = parse_arguments(argv)
    base_directory = resolve_run_directory(arguments.run, arguments.outputs_dir)
    base = load_run(base_directory.path)
    generators = seeded_generators(arguments.seed)
    # The model, the item count and the dataset come from the base run, so that --finetune can load its weights.
    config = _config_from_base(arguments, base.config)
    train_split = load_split(config.data.dataset_dir, SplitName.TRAIN)
    test_split = load_split(config.data.dataset_dir, SplitName.TEST)

    plain_adjacency = DegreeNormalizedAdjacency()
    batch_size = config.data.batch_size
    validation_split = _base_validation_split(base.config)
    validation_loader = session_loader(validation_split, plain_adjacency, batch_size, generators.numpy, shuffle=False)
    validation_embeddings = compute_session_embeddings(base.model, validation_loader, arguments.embedding_device)
    gaussian_mixture = fit_session_gmm(validation_embeddings, arguments.gmm_clusters, generators.numpy)
    train_loader = session_loader(train_split, plain_adjacency, batch_size, generators.numpy, shuffle=False)
    embeddings = compute_session_embeddings(base.model, train_loader, arguments.embedding_device)
    labels = gaussian_mixture.predict(embeddings)
    logger.info("Sessions per cluster: %s", np.bincount(labels, minlength=arguments.gmm_clusters).tolist())

    cluster_splits = split_by_cluster(train_split, labels, arguments.gmm_clusters)
    for cluster, cluster_split in enumerate(cluster_splits):
        splits = _cluster_training_splits(cluster_split, test_split, config, generators)
        if splits is None:
            logger.warning(
                "Skipping cluster %d: %d sessions are too few for batches of %d",
                cluster,
                len(cluster_split),
                config.data.batch_size,
            )
            continue
        model = _cluster_model(arguments, base_directory.path, config, generators)
        run_directory = train_and_test(
            config,
            model,
            DegreeNormalizedAdjacency(),
            splits,
            generators,
            arguments.outputs_dir,
            arguments.accelerator,
        )
        (run_directory.path / _LEGACY_FILE).write_text(
            json.dumps(
                {
                    "experiment": "switch_case",
                    "base_run_id": base.run_id,
                    "cluster": cluster,
                    "base_seed": base.config.seed,
                    "gmm_clusters": arguments.gmm_clusters,
                    "cluster_train_sessions": len(splits.train),
                    "finetune": arguments.finetune,
                },
                indent=2,
            )
        )


def _base_validation_split(base: TrainingRunConfig) -> SessionSplit:
    """The base run's validation split, redrawn: training entry points draw it first from the seeded generator."""
    if base.data.validation_portion <= 0:
        raise ValueError("the base run held out no validation sessions, so there is nothing to fit the GMM on")
    return load_training_splits(
        base.data.dataset_dir, base.data.validation_portion, seeded_generators(base.seed).numpy
    ).validation


def _config_from_base(arguments: argparse.Namespace, base: TrainingRunConfig) -> TrainingRunConfig:
    config = training_run_config(arguments, base.item_count, enrichment=None)
    return replace(
        config,
        model=base.model,
        recommender=base.recommender,
        data=replace(config.data, dataset=base.data.dataset, dataset_dir=base.data.dataset_dir),
    )


def _cluster_training_splits(
    cluster_split: SessionSplit, test_split: SessionSplit, config: TrainingRunConfig, generators: SeededGenerators
) -> TrainingSplits | None:
    """None when the cluster cannot fill one training batch and one validation session."""
    train, validation = split_validation(cluster_split, config.data.validation_portion, generators.numpy)
    if len(train) < config.data.batch_size or len(validation) == 0:
        return None
    return TrainingSplits(train=train, validation=validation, test=test_split)


def _cluster_model(
    arguments: argparse.Namespace, base_run_dir: Path, config: TrainingRunConfig, generators: SeededGenerators
) -> SessionRecommender:
    if arguments.finetune:
        return load_run(base_run_dir).model
    return build_recommender(config.model, config.recommender, config.item_count, generator=generators.torch)


if __name__ == "__main__":
    main()
