import json
import pickle
from dataclasses import asdict
from pathlib import Path

import numpy as np

from session_recommendation.knowledge.item_clusters import ItemClusterKnowledge, KnowledgeMetadata

_ARRAYS_FILE = "knowledge.npz"
_METADATA_FILE = "metadata.json"
_GAUSSIAN_MIXTURE_FILE = "gaussian_mixture.pkl"


def save_knowledge(knowledge: ItemClusterKnowledge, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(
        directory / _ARRAYS_FILE,
        item_labels=knowledge.item_labels,
        cluster_centers=knowledge.cluster_centers,
    )
    (directory / _METADATA_FILE).write_text(json.dumps(asdict(knowledge.metadata), indent=2))
    if knowledge.gaussian_mixture is not None:
        with (directory / _GAUSSIAN_MIXTURE_FILE).open("wb") as file:
            pickle.dump(knowledge.gaussian_mixture, file)


def load_knowledge(directory: Path) -> ItemClusterKnowledge:
    """Loads knowledge saved by `save_knowledge`. The pickled mixture must come from a trusted source."""
    with np.load(directory / _ARRAYS_FILE) as arrays:
        item_labels = arrays["item_labels"]
        cluster_centers = arrays["cluster_centers"]
    metadata = KnowledgeMetadata(**json.loads((directory / _METADATA_FILE).read_text()))
    gaussian_mixture_path = directory / _GAUSSIAN_MIXTURE_FILE
    gaussian_mixture = None
    if gaussian_mixture_path.exists():
        with gaussian_mixture_path.open("rb") as file:
            gaussian_mixture = pickle.load(file)
    return ItemClusterKnowledge(item_labels, cluster_centers, metadata, gaussian_mixture)
