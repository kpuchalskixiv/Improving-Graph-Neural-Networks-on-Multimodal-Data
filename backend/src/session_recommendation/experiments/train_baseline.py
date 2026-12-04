"""First pass: train a session recommender on the plain SR-GNN session graphs."""

import argparse
import logging
from collections.abc import Sequence

from session_recommendation.experiments.model_building import build_recommender
from session_recommendation.experiments.training_arguments import (
    add_training_arguments,
    dataset_dir,
    parse_training_arguments,
    training_run_config,
)
from session_recommendation.experiments.training_run import load_training_splits, seeded_generators, train_and_test
from session_recommendation.session_graph.degree_normalized_adjacency import DegreeNormalizedAdjacency


def parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser)
    return parse_training_arguments(parser, argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    arguments = parse_arguments(argv)
    generators = seeded_generators(arguments.seed)
    splits = load_training_splits(dataset_dir(arguments), arguments.valid_portion, generators.numpy)
    config = training_run_config(arguments, splits.item_count, enrichment=None)
    model = build_recommender(config.model, config.recommender, config.item_count, generator=generators.torch)
    train_and_test(
        config, model, DegreeNormalizedAdjacency(), splits, generators, arguments.outputs_dir, arguments.accelerator
    )


if __name__ == "__main__":
    main()
