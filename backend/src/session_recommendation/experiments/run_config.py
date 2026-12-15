import types
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

from session_recommendation.enrichment.normalization import AdjacencyNormalization
from session_recommendation.models.config import RecommenderConfig
from session_recommendation.training.module import OptimizationConfig
from session_recommendation.training.trainer import TrackingConfig


class ModelName(Enum):
    SRGNN = "srgnn"
    TAGNN = "tagnn"


class EnrichmentKind(Enum):
    CLUSTER_DISTANCE = "cluster-distance"
    ITEM_DISTANCE = "item-distance"


@dataclass(frozen=True, slots=True)
class DataConfig:
    dataset: str
    dataset_dir: Path
    batch_size: int
    validation_portion: float


@dataclass(frozen=True, slots=True)
class NoiseConfig:
    """Sparse Gaussian noise on the enriched adjacency; `std` 0 adds none."""

    probability: float
    mean: float
    std: float


@dataclass(frozen=True, slots=True)
class EnrichmentConfig:
    """How the train split's adjacency is enriched with first-pass knowledge.

    `source` is the knowledge directory for `CLUSTER_DISTANCE` and the run
    directory whose item embeddings are used for `ITEM_DISTANCE`.
    `prenormalized_distances` applies only to `CLUSTER_DISTANCE`.
    """

    kind: EnrichmentKind
    source: Path
    augmentation_probability: float
    normalization: AdjacencyNormalization
    clip_threshold: float | None
    prenormalized_distances: bool
    noise: NoiseConfig


@dataclass(frozen=True, slots=True)
class TrainingRunConfig:
    """Everything a training run was started with; `config.json` of a run holds it.

    `tracking` is None when the run was not tracked in W&B, and `enrichment`
    None for a baseline run.
    """

    model: ModelName
    recommender: RecommenderConfig
    item_count: int
    data: DataConfig
    optimization: OptimizationConfig
    max_epochs: int
    patience: int
    seed: int
    tracking: TrackingConfig | None
    enrichment: EnrichmentConfig | None


def run_config_to_json(config: TrainingRunConfig) -> dict[str, Any]:
    """A JSON-friendly form: Enums by value, paths as strings, tuples as lists."""
    return _to_json_value(config)


def run_config_from_json(data: Mapping[str, Any]) -> TrainingRunConfig:
    return _from_json_value(TrainingRunConfig, data)


def _to_json_value(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _to_json_value(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_to_json_value(item) for item in value]
    return value


def _from_json_value(annotation: Any, value: Any) -> Any:
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        if value is None:
            return None
        (present_type,) = (argument for argument in get_args(annotation) if argument is not type(None))
        return _from_json_value(present_type, value)
    if origin is tuple:
        item_type = get_args(annotation)[0]
        return tuple(_from_json_value(item_type, item) for item in value)
    if isinstance(annotation, type) and is_dataclass(annotation):
        field_types = get_type_hints(annotation)
        return annotation(**{name: _from_json_value(field_types[name], item) for name, item in value.items()})
    if isinstance(annotation, type) and issubclass(annotation, Enum | Path):
        return annotation(value)
    return value
