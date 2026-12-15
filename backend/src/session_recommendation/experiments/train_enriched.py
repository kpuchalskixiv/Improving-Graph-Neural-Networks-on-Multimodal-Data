"""Second pass: train a session recommender whose train graphs are enriched with first-pass knowledge."""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from session_recommendation.enrichment.cluster_distance import ClusterDistanceAdjacency
from session_recommendation.enrichment.item_distance import ItemDistanceAdjacency
from session_recommendation.enrichment.noise import NoisyAdjacency
from session_recommendation.enrichment.normalization import AdjacencyNormalization
from session_recommendation.experiments.model_building import build_recommender
from session_recommendation.experiments.run_config import EnrichmentConfig, EnrichmentKind, NoiseConfig
from session_recommendation.experiments.run_directory import resolve_run_directory
from session_recommendation.experiments.run_loading import load_run
from session_recommendation.experiments.training_arguments import (
    add_training_arguments,
    dataset_dir,
    parse_training_arguments,
    training_run_config,
)
from session_recommendation.experiments.training_run import load_training_splits, seeded_generators, train_and_test
from session_recommendation.knowledge.storage import load_knowledge
from session_recommendation.session_graph.adjacency import AdjacencyBuilder

logger = logging.getLogger(__name__)


def parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser)
    enrichment = parser.add_argument_group("enrichment")
    enrichment.add_argument("--enrichment", required=True, choices=[kind.value for kind in EnrichmentKind])
    enrichment.add_argument("--knowledge", type=Path, help="knowledge directory, for cluster-distance")
    enrichment.add_argument("--embeddings-run", help="run id or run directory, for item-distance")
    enrichment.add_argument("--augment-p", type=float, default=1.0, help="probability of enriching a transition")
    normalization = enrichment.add_mutually_exclusive_group()
    normalization.add_argument("--augment-normalize", action="store_true", help="degree normalization")
    normalization.add_argument("--augment-clip", type=float, help="clip at this weight, then divide by the total")
    enrichment.add_argument(
        "--augment-prenormalize-distances",
        action="store_true",
        help="row-normalize the cluster affinities, for cluster-distance",
    )
    enrichment.add_argument("--augment-noise-p", type=float, default=0.0, help="probability of noise on an entry")
    enrichment.add_argument("--augment-mean", type=float, default=0.01, help="mean of the Gaussian noise")
    enrichment.add_argument("--augment-std", type=float, default=0.0, help="std of the noise; 0 adds none")
    arguments = parse_training_arguments(parser, argv)
    _require_consistent_enrichment(parser, arguments)
    return arguments


def _require_consistent_enrichment(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> None:
    if arguments.augment_clip is not None and arguments.augment_clip <= 0:
        parser.error("--augment-clip must be positive")
    match EnrichmentKind(arguments.enrichment):
        case EnrichmentKind.CLUSTER_DISTANCE:
            if arguments.knowledge is None or arguments.embeddings_run is not None:
                parser.error("cluster-distance takes --knowledge and not --embeddings-run")
        case EnrichmentKind.ITEM_DISTANCE:
            if arguments.embeddings_run is None or arguments.knowledge is not None:
                parser.error("item-distance takes --embeddings-run and not --knowledge")
            if arguments.augment_prenormalize_distances:
                parser.error("--augment-prenormalize-distances applies only to cluster-distance")


def adjacency_normalization(normalize: bool, clip_threshold: float | None) -> AdjacencyNormalization:
    """The thesis flags: `--augment-normalize`, `--augment-clip`, or neither for raw weights."""
    if normalize:
        return AdjacencyNormalization.DEGREE
    if clip_threshold is not None:
        return AdjacencyNormalization.CLIPPED_TOTAL
    return AdjacencyNormalization.RAW


def enrichment_config(arguments: argparse.Namespace, source: Path) -> EnrichmentConfig:
    return EnrichmentConfig(
        kind=EnrichmentKind(arguments.enrichment),
        source=source,
        augmentation_probability=arguments.augment_p,
        normalization=adjacency_normalization(arguments.augment_normalize, arguments.augment_clip),
        clip_threshold=arguments.augment_clip,
        prenormalized_distances=arguments.augment_prenormalize_distances,
        noise=NoiseConfig(
            probability=arguments.augment_noise_p, mean=arguments.augment_mean, std=arguments.augment_std
        ),
    )


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    arguments = parse_arguments(argv)
    generators = seeded_generators(arguments.seed)
    splits = load_training_splits(dataset_dir(arguments), arguments.valid_portion, generators.numpy)
    enrichment = enrichment_config(arguments, _enrichment_source(arguments))
    train_adjacency = _train_adjacency(enrichment, splits.item_count, generators.numpy)
    config = training_run_config(arguments, splits.item_count, enrichment)
    model = build_recommender(config.model, config.recommender, config.item_count, generator=generators.torch)
    train_and_test(config, model, train_adjacency, splits, generators, arguments.outputs_dir, arguments.accelerator)


def _enrichment_source(arguments: argparse.Namespace) -> Path:
    match EnrichmentKind(arguments.enrichment):
        case EnrichmentKind.CLUSTER_DISTANCE:
            return arguments.knowledge.resolve()
        case EnrichmentKind.ITEM_DISTANCE:
            return resolve_run_directory(arguments.embeddings_run, arguments.outputs_dir).path.resolve()


def _train_adjacency(enrichment: EnrichmentConfig, item_count: int, rng: np.random.Generator) -> AdjacencyBuilder:
    enriched = _enriched_adjacency(enrichment, item_count, rng)
    noise = enrichment.noise
    if noise.std == 0:
        if noise.probability > 0:
            logger.warning("--augment-noise-p is %s but --augment-std is 0, so no noise is added", noise.probability)
        return enriched
    if noise.probability == 0:
        logger.warning("--augment-std is %s but --augment-noise-p is 0, so no noise is added", noise.std)
    return NoisyAdjacency(enriched, noise_probability=noise.probability, mean=noise.mean, std=noise.std, rng=rng)


def _enriched_adjacency(enrichment: EnrichmentConfig, item_count: int, rng: np.random.Generator) -> AdjacencyBuilder:
    match enrichment.kind:
        case EnrichmentKind.CLUSTER_DISTANCE:
            knowledge = load_knowledge(enrichment.source)
            _require_item_count(len(knowledge.item_labels), item_count, enrichment.source)
            return ClusterDistanceAdjacency(
                knowledge,
                augmentation_probability=enrichment.augmentation_probability,
                normalization=enrichment.normalization,
                prenormalized_distances=enrichment.prenormalized_distances,
                rng=rng,
                clip_threshold=enrichment.clip_threshold,
            )
        case EnrichmentKind.ITEM_DISTANCE:
            source_model = load_run(enrichment.source).model
            _require_item_count(source_model.item_count, item_count, enrichment.source)
            return ItemDistanceAdjacency(
                source_model.item_embeddings().detach().numpy(),
                augmentation_probability=enrichment.augmentation_probability,
                normalization=enrichment.normalization,
                rng=rng,
                clip_threshold=enrichment.clip_threshold,
            )


def _require_item_count(source_item_count: int, item_count: int, source: Path) -> None:
    if source_item_count != item_count:
        raise ValueError(f"{source} covers {source_item_count} item ids but the dataset has {item_count}")


if __name__ == "__main__":
    main()
