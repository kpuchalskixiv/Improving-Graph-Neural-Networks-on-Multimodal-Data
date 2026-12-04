"""Legacy GM-GNN: train SR-GNN whose readout embeds the session's mixture component, from a gmm knowledge artifact."""

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from sklearn.mixture import GaussianMixture

from session_recommendation.experiments.training_arguments import (
    add_training_arguments,
    dataset_dir,
    parse_training_arguments,
    training_run_config,
)
from session_recommendation.experiments.training_run import load_training_splits, seeded_generators, train_and_test
from session_recommendation.knowledge.storage import load_knowledge
from session_recommendation.legacy.gm_gnn.model import GMGNN
from session_recommendation.session_graph.degree_normalized_adjacency import DegreeNormalizedAdjacency

logger = logging.getLogger(__name__)

_LEGACY_FILE = "legacy.json"


def parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser)
    parser.add_argument("--knowledge", type=Path, required=True, help="knowledge directory extracted with gmm")
    return parse_training_arguments(parser, argv)


def _load_item_mixture(knowledge_dir: Path, item_count: int, hidden_size: int) -> GaussianMixture:
    knowledge = load_knowledge(knowledge_dir)
    if knowledge.gaussian_mixture is None:
        raise ValueError(f"{knowledge_dir} holds {knowledge.metadata.algorithm} knowledge, which has no mixture")
    if len(knowledge.item_labels) != item_count:
        raise ValueError(
            f"{knowledge_dir} covers {len(knowledge.item_labels)} item ids but the dataset has {item_count}"
        )
    if knowledge.metadata.hidden_size != hidden_size:
        raise ValueError(f"{knowledge_dir} has hidden size {knowledge.metadata.hidden_size}, not {hidden_size}")
    return knowledge.gaussian_mixture


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    arguments = parse_arguments(argv)
    knowledge_dir = arguments.knowledge.resolve()
    generators = seeded_generators(arguments.seed)
    splits = load_training_splits(dataset_dir(arguments), arguments.valid_portion, generators.numpy)
    mixture = _load_item_mixture(knowledge_dir, splits.item_count, arguments.hidden_size)
    # GM-GNN has its own transform over [attended, last click, cluster], so the run is recorded as non-hybrid.
    arguments.nonhybrid = True
    config = training_run_config(arguments, splits.item_count, enrichment=None)
    model = GMGNN(config.recommender, config.item_count, mixture, generator=generators.torch)
    run_directory = train_and_test(
        config, model, DegreeNormalizedAdjacency(), splits, generators, arguments.outputs_dir, arguments.accelerator
    )
    (run_directory.path / _LEGACY_FILE).write_text(
        json.dumps({"variant": "gm-gnn", "knowledge": str(knowledge_dir)}, indent=2)
    )


if __name__ == "__main__":
    main()
