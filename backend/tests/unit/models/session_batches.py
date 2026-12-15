import torch

from session_recommendation.session_graph.batch import SessionGraphBatch

ITEM_COUNT = 8
HIDDEN_SIZE = 6


def build_batch(seed: int = 0) -> SessionGraphBatch:
    generator = torch.Generator().manual_seed(seed)
    return SessionGraphBatch(
        items=torch.tensor([[0, 3, 5, 7], [0, 2, 4, 0], [0, 6, 0, 0]]),
        adjacency=torch.rand(3, 4, 8, generator=generator),
        alias_indices=torch.tensor([[1, 2, 1, 3, 0], [1, 2, 0, 0, 0], [1, 0, 0, 0, 0]]),
        mask=torch.tensor(
            [[True, True, True, True, False], [True, True, False, False, False], [True, False, False, False, False]]
        ),
        targets=torch.tensor([1, 4, 2]),
    )
