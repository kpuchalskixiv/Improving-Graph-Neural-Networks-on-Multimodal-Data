"""Cluster training sessions by a Gaussian mixture over their embeddings."""

import logging

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.mixture import GaussianMixture
from torch.utils.data import DataLoader

from session_recommendation.data.sessions import SessionSplit
from session_recommendation.models.protocol import SessionRecommender
from session_recommendation.session_graph.batch import SessionGraphBatch

logger = logging.getLogger(__name__)


def compute_session_embeddings(
    model: SessionRecommender, loader: DataLoader[SessionGraphBatch], device: str
) -> NDArray[np.float32]:
    """Session embeddings in loader order, float [sessions, hidden]."""
    model.to(device).eval()
    with torch.no_grad():
        return np.concatenate([model.session_embeddings(batch.to(device)).cpu().numpy() for batch in loader]).astype(
            np.float32
        )


def fit_session_gmm(
    session_embeddings: NDArray[np.floating], n_components: int, rng: np.random.Generator
) -> GaussianMixture:
    gaussian_mixture = GaussianMixture(
        n_components=n_components,
        n_init=2,
        init_params="k-means++",
        random_state=int(rng.integers(2**31 - 1)),
    )
    gaussian_mixture.fit(session_embeddings)
    logger.info("Fitted a session gaussian mixture with %d components", n_components)
    return gaussian_mixture


def split_by_cluster(split: SessionSplit, labels: NDArray[np.integer], n_components: int) -> list[SessionSplit]:
    """One split per cluster index, empty for a cluster no session was assigned to."""
    return [_select(split, np.flatnonzero(labels == cluster)) for cluster in range(n_components)]


def _select(split: SessionSplit, indices: NDArray[np.integer]) -> SessionSplit:
    return SessionSplit(
        sessions=[split.sessions[index] for index in indices],
        targets=[split.targets[index] for index in indices],
    )
