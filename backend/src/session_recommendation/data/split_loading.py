import pickle
from enum import Enum
from pathlib import Path

from session_recommendation.data.sessions import SessionSplit


class SplitName(Enum):
    TRAIN = "train"
    TEST = "test"


def load_split(dataset_dir: Path, split: SplitName) -> SessionSplit:
    """Read `<dataset_dir>/<split>.txt`, a pickled `(sessions, targets)` tuple."""
    with (dataset_dir / f"{split.value}.txt").open("rb") as split_file:
        sessions, targets = pickle.load(split_file)
    return SessionSplit(sessions=sessions, targets=targets)
