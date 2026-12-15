import pickle
from enum import Enum
from pathlib import Path

from session_recommendation.data.sessions import SessionSplit


class SplitName(Enum):
    TRAIN = "train"
    TEST = "test"


# Preprocessed test splits also carry the session id of every example and the ids of their sessions,
# `(sessions, targets, example_session_ids, session_ids)`; the original SR-GNN test files do not.
_FIELD_COUNTS = {SplitName.TRAIN: (2,), SplitName.TEST: (2, 4)}


def load_split(dataset_dir: Path, split: SplitName) -> SessionSplit:
    """Read `<dataset_dir>/<split>.txt`, a pickled tuple that starts with `(sessions, targets)`.

    Raises ValueError when the pickle is not a tuple with a field count this split is written with.
    """
    path = dataset_dir / f"{split.value}.txt"
    with path.open("rb") as split_file:
        fields = pickle.load(split_file)
    if not isinstance(fields, tuple):
        raise ValueError(f"{path} must hold a tuple, got {type(fields).__name__}")
    expected_counts = _FIELD_COUNTS[split]
    if len(fields) not in expected_counts:
        raise ValueError(f"{path} must hold {' or '.join(map(str, expected_counts))} fields, got {len(fields)}")
    sessions, targets = fields[0], fields[1]
    return SessionSplit(sessions=sessions, targets=targets)
