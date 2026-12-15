from pathlib import Path

import pytest

from session_recommendation.enrichment.normalization import AdjacencyNormalization
from session_recommendation.experiments.run_config import EnrichmentConfig, EnrichmentKind, NoiseConfig
from session_recommendation.experiments.train_enriched import (
    adjacency_normalization,
    enrichment_config,
    parse_arguments,
)

SOURCE = Path("/outputs/knowledge/run-kmeans-4")


@pytest.mark.parametrize(
    ("normalize", "clip_threshold", "normalization"),
    [
        (True, None, AdjacencyNormalization.DEGREE),
        (False, 2.0, AdjacencyNormalization.CLIPPED_TOTAL),
        (False, None, AdjacencyNormalization.RAW),
    ],
)
def test_thesis_normalization_flags_map_onto_a_normalization(
    normalize: bool, clip_threshold: float | None, normalization: AdjacencyNormalization
) -> None:
    # Arrange
    flags = (normalize, clip_threshold)

    # Act
    result = adjacency_normalization(*flags)

    # Assert
    assert result is normalization


def test_enrichment_defaults_are_the_thesis_defaults() -> None:
    # Arrange
    arguments = parse_arguments(["--enrichment", "cluster-distance", "--knowledge", str(SOURCE)])

    # Act
    config = enrichment_config(arguments, SOURCE)

    # Assert
    assert config == EnrichmentConfig(
        kind=EnrichmentKind.CLUSTER_DISTANCE,
        source=SOURCE,
        augmentation_probability=1.0,
        normalization=AdjacencyNormalization.RAW,
        clip_threshold=None,
        prenormalized_distances=False,
        noise=NoiseConfig(probability=0.0, mean=0.01, std=0.0),
    )


def test_enrichment_flags_map_onto_the_config() -> None:
    # Arrange
    arguments = parse_arguments(
        ["--enrichment", "item-distance", "--embeddings-run", "abc", "--augment-p", "0.5",
         "--augment-clip", "3", "--augment-noise-p", "0.2", "--augment-mean", "0.0", "--augment-std", "0.1"]
    )  # fmt: skip

    # Act
    config = enrichment_config(arguments, SOURCE)

    # Assert
    assert config.kind is EnrichmentKind.ITEM_DISTANCE
    assert config.augmentation_probability == 0.5
    assert (config.normalization, config.clip_threshold) == (AdjacencyNormalization.CLIPPED_TOTAL, 3.0)
    assert config.noise == NoiseConfig(probability=0.2, mean=0.0, std=0.1)


@pytest.mark.parametrize(
    "argv",
    [
        ["--enrichment", "cluster-distance"],
        ["--enrichment", "cluster-distance", "--knowledge", "k", "--embeddings-run", "r"],
        ["--enrichment", "item-distance"],
        ["--enrichment", "item-distance", "--embeddings-run", "r", "--knowledge", "k"],
        ["--enrichment", "item-distance", "--embeddings-run", "r", "--augment-prenormalize-distances"],
        ["--enrichment", "cluster-distance", "--knowledge", "k", "--augment-normalize", "--augment-clip", "2"],
        ["--enrichment", "cluster-distance", "--knowledge", "k", "--augment-clip", "0"],
        ["--enrichment", "cluster-distance", "--knowledge", "k", "--augment-clip", "-1"],
    ],
)
def test_inconsistent_enrichment_flags_are_rejected(argv: list[str]) -> None:
    # Arrange
    enrichment_argv = argv

    # Act
    with pytest.raises(SystemExit) as exit_info:
        parse_arguments(enrichment_argv)

    # Assert
    assert exit_info.value.code == 2
