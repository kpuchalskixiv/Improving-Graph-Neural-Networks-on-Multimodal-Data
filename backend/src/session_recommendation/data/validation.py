import numpy as np

from session_recommendation.data.sessions import SessionSplit


def split_validation(
    split: SessionSplit, portion: float, rng: np.random.Generator
) -> tuple[SessionSplit, SessionSplit]:
    """Randomly hold out `portion` of the sessions; returns `(train, validation)`."""
    order = rng.permutation(len(split))
    train_size = round(len(split) * (1.0 - portion))
    return _subset(split, order[:train_size]), _subset(split, order[train_size:])


def _subset(split: SessionSplit, indices: np.ndarray) -> SessionSplit:
    return SessionSplit(
        sessions=[split.sessions[index] for index in indices],
        targets=[split.targets[index] for index in indices],
    )
