from dataclasses import dataclass

import numpy as np

from session_recommendation.srgnn_datasets import SRGNN_sampler


@dataclass(frozen=True, slots=True)
class _SizedDataset:
    length: int


def test_sampler_yields_every_index_once_when_shuffling() -> None:
    # Arrange
    sampler = SRGNN_sampler(_SizedDataset(length=10), batch_size=4, shuffle=True, rng=np.random.default_rng(7))

    # Act
    batches = list(sampler)

    # Assert
    assert [len(batch) for batch in batches] == [4, 4, 2]
    assert sorted(np.concatenate(batches).tolist()) == list(range(10))


def test_sampler_drops_incomplete_last_batch_when_drop_last() -> None:
    # Arrange
    sampler = SRGNN_sampler(_SizedDataset(length=10), batch_size=4, drop_last=True)

    # Act
    batches = list(sampler)

    # Assert
    assert [batch.tolist() for batch in batches] == [[0, 1, 2, 3], [4, 5, 6, 7]]
