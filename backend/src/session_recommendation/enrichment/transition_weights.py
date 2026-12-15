from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, eq=False)
class TransitionWeights:
    """Edge weights of one session before normalization.

    `weights[source, target]` is the weight of the edge source -> target.
    `loop_edges` are the augmented transitions whose two ends coincide in
    knowledge space (the same item, or two items of one cluster); they carry
    no weight here, because the normalization assigns it.
    """

    weights: NDArray[np.float64]
    loop_edges: tuple[tuple[int, int], ...]


def weigh_transitions(
    node_count: int,
    transitions: Sequence[tuple[int, int]],
    augmentation_probability: float,
    rng: np.random.Generator,
    *,
    is_loop: Callable[[int, int], bool],
    augmented_weight: Callable[[int, int], float],
) -> TransitionWeights:
    """Draws once per transition, in click order, whether to augment it.

    An augmented transition gets `augmented_weight`, or becomes a loop edge
    when `is_loop` holds; any other transition gets weight 1. Among weighted
    transitions of one edge the last one wins. An edge that is a loop edge
    for any of its transitions ends with the loop weight whatever the order,
    because the normalization assigns loop weights over these weights.
    """
    weights = np.zeros((node_count, node_count))
    loop_edges: list[tuple[int, int]] = []
    for source, target in transitions:
        if rng.random() >= augmentation_probability:
            weights[source, target] = 1.0
        elif is_loop(source, target):
            loop_edges.append((source, target))
        else:
            weights[source, target] = augmented_weight(source, target)
    return TransitionWeights(weights=weights, loop_edges=tuple(loop_edges))
