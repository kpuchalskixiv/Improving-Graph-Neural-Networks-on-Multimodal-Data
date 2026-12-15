"""Train SR-GNN or TAGNN from Item2Vec initial item embeddings, the thesis's preliminary experiment."""

import argparse
import json
import logging
import pickle
from collections.abc import Sequence

import torch

from session_recommendation.experiments.run_config import ModelName
from session_recommendation.experiments.training_arguments import (
    add_training_arguments,
    dataset_dir,
    parse_training_arguments,
    training_run_config,
)
from session_recommendation.experiments.training_run import load_training_splits, seeded_generators, train_and_test
from session_recommendation.legacy.item2vec.embeddings import initial_item_embeddings
from session_recommendation.models.protocol import SessionRecommender
from session_recommendation.models.srgnn import SRGNN
from session_recommendation.models.tagnn import TAGNN
from session_recommendation.session_graph.degree_normalized_adjacency import DegreeNormalizedAdjacency

logger = logging.getLogger(__name__)

# The corpus is the renumbered train sessions of `all_train_seq.txt`. The thesis code trained on
# `w2v_df.csv`, the raw clicks of all sessions filtered to train items, which the new preprocessing
# no longer writes, so these vectors differ from the thesis's.
_TRAIN_SEQUENCES_FILE = "all_train_seq.txt"


def parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser)
    parser.add_argument("--item2vec-epochs", type=int, default=10, help="word2vec epochs; the thesis used 10")
    return parse_training_arguments(parser, argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    arguments = parse_arguments(argv)
    generators = seeded_generators(arguments.seed)
    directory = dataset_dir(arguments)
    splits = load_training_splits(directory, arguments.valid_portion, generators.numpy)
    config = training_run_config(arguments, splits.item_count, enrichment=None)

    with (directory / _TRAIN_SEQUENCES_FILE).open("rb") as sequences_file:
        sequences: list[list[int]] = pickle.load(sequences_file)
    embeddings = initial_item_embeddings(
        sequences, config.item_count, config.recommender.hidden_size, generators.numpy, arguments.item2vec_epochs
    )
    logger.info("Item2Vec embeddings trained on %d sessions", len(sequences))
    initial = torch.from_numpy(embeddings).float()
    match config.model:
        case ModelName.SRGNN:
            model: SessionRecommender = SRGNN(
                config.recommender, config.item_count, initial, generator=generators.torch
            )
        case ModelName.TAGNN:
            model = TAGNN(config.recommender, config.item_count, initial, generator=generators.torch)

    run = train_and_test(
        config, model, DegreeNormalizedAdjacency(), splits, generators, arguments.outputs_dir, arguments.accelerator
    )
    legacy = {
        "experiment": "item2vec",
        "item2vec_epochs": arguments.item2vec_epochs,
        "unfreeze_epoch": arguments.unfreeze_epoch,
        "training_sessions": len(sequences),
    }
    (run.path / "legacy.json").write_text(json.dumps(legacy, indent=2))


if __name__ == "__main__":
    main()
