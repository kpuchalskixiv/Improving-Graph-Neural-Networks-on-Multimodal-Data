from enum import Enum

import numpy as np
from numpy.typing import NDArray

from session_recommendation.enrichment.transition_weights import TransitionWeights


class AdjacencyNormalization(Enum):
    """How augmented transition weights become the model's adjacency matrices.

    `DEGREE`: for the incoming matrix a loop edge gets max(1, 2 * the largest
    weight into its source), for the outgoing matrix max(1, 2 * the largest
    weight out of its source); each node's weights are then divided by their
    sum, as in the SR-GNN baseline.
    `CLIPPED_TOTAL`: a loop edge gets the clip threshold, every weight is
    clipped to it, and the matrix is divided by its total weight.
    `RAW`: a loop edge gets max(1, 2 * the largest weight into its source);
    the weights are otherwise kept as they are.
    """

    DEGREE = "degree"
    CLIPPED_TOTAL = "clipped_total"
    RAW = "raw"


def require_consistent_clip_threshold(normalization: AdjacencyNormalization, clip_threshold: float | None) -> None:
    if normalization is AdjacencyNormalization.CLIPPED_TOTAL:
        if clip_threshold is None or clip_threshold <= 0:
            raise ValueError(f"{normalization} needs a positive clip_threshold, got {clip_threshold}")
    elif clip_threshold is not None:
        raise ValueError(f"clip_threshold applies only to {AdjacencyNormalization.CLIPPED_TOTAL}, not {normalization}")


def normalize_transition_weights(
    transition_weights: TransitionWeights,
    normalization: AdjacencyNormalization,
    clip_threshold: float | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Returns `(incoming, outgoing)` in the orientation of `AdjacencyBuilder`."""
    weights, loop_edges = transition_weights.weights, transition_weights.loop_edges
    match normalization:
        case AdjacencyNormalization.DEGREE:
            return _degree_normalized(weights, loop_edges)
        case AdjacencyNormalization.CLIPPED_TOTAL:
            if clip_threshold is None:
                raise ValueError(f"{normalization} needs a clip_threshold")
            return _clipped_total_normalized(weights, loop_edges, clip_threshold)
        case AdjacencyNormalization.RAW:
            return _raw(weights, loop_edges)


def _degree_normalized(
    weights: NDArray[np.float64], loop_edges: tuple[tuple[int, int], ...]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    incoming_weights = _with_loop_weights(weights, loop_edges, np.maximum(1.0, 2 * weights.max(axis=0)))
    outgoing_weights = _with_loop_weights(weights, loop_edges, np.maximum(1.0, 2 * weights.max(axis=1)))
    return _row_normalized(incoming_weights.T), _row_normalized(outgoing_weights)


def _clipped_total_normalized(
    weights: NDArray[np.float64], loop_edges: tuple[tuple[int, int], ...], clip_threshold: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    loop_weights = np.full(len(weights), clip_threshold)
    clipped = np.clip(_with_loop_weights(weights, loop_edges, loop_weights), 0.0, clip_threshold)
    total_weight = clipped.sum()
    if total_weight:
        clipped = clipped / total_weight
    return clipped.T.copy(), clipped


def _raw(
    weights: NDArray[np.float64], loop_edges: tuple[tuple[int, int], ...]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    weighted = _with_loop_weights(weights, loop_edges, np.maximum(1.0, 2 * weights.max(axis=0)))
    return weighted.T.copy(), weighted


def _with_loop_weights(
    weights: NDArray[np.float64],
    loop_edges: tuple[tuple[int, int], ...],
    loop_weight_by_source: NDArray[np.float64],
) -> NDArray[np.float64]:
    # The thesis indexes the loop weight by the edge's source even for an edge
    # between two items of one cluster, so `[source]` and not `[target]` is kept.
    weighted = weights.copy()
    for source, target in loop_edges:
        weighted[source, target] = loop_weight_by_source[source]
    return weighted


def _row_normalized(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    row_sums = matrix.sum(axis=1, keepdims=True)
    return matrix / np.where(row_sums == 0, 1.0, row_sums)
