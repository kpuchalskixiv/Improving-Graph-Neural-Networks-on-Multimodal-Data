import numpy as np
import pytest

from session_recommendation.data.batch_sampler import SessionBatchSampler


def test_sampler_yields_every_index_once_when_shuffling() -> None:
    # Arrange
    sampler = SessionBatchSampler(range(10), batch_size=4, rng=np.random.default_rng(7), shuffle=True)

    # Act
    batches = list(sampler)

    # Assert
    assert [len(batch) for batch in batches] == [4, 4, 2]
    assert sorted(np.concatenate(batches).tolist()) == list(range(10))


def test_sampler_keeps_order_without_shuffle() -> None:
    # Arrange
    sampler = SessionBatchSampler(range(5), batch_size=2, rng=np.random.default_rng(0))

    # Act
    batches = list(sampler)

    # Assert
    assert [batch.tolist() for batch in batches] == [[0, 1], [2, 3], [4]]


def test_sampler_drops_incomplete_last_batch_when_drop_last() -> None:
    # Arrange
    sampler = SessionBatchSampler(range(10), batch_size=4, rng=np.random.default_rng(0), drop_last=True)

    # Act
    batches = list(sampler)

    # Assert
    assert [batch.tolist() for batch in batches] == [[0, 1, 2, 3], [4, 5, 6, 7]]


def test_sampler_shuffles_repeatably_under_same_seed() -> None:
    # Arrange
    first = SessionBatchSampler(range(10), batch_size=3, rng=np.random.default_rng(3), shuffle=True)
    second = SessionBatchSampler(range(10), batch_size=3, rng=np.random.default_rng(3), shuffle=True)

    # Act
    first_batches = [batch.tolist() for batch in first]
    second_batches = [batch.tolist() for batch in second]

    # Assert
    assert first_batches == second_batches


def test_sampler_yields_all_full_batches_when_length_is_exact_multiple() -> None:
    # Arrange
    sampler = SessionBatchSampler(range(8), batch_size=4, rng=np.random.default_rng(0))

    # Act
    batches = list(sampler)

    # Assert
    assert [batch.tolist() for batch in batches] == [[0, 1, 2, 3], [4, 5, 6, 7]]


def test_sampler_keeps_last_full_batch_with_drop_last_when_length_is_exact_multiple() -> None:
    # Arrange
    sampler = SessionBatchSampler(range(8), batch_size=4, rng=np.random.default_rng(0), drop_last=True)

    # Act
    batches = list(sampler)

    # Assert
    assert [batch.tolist() for batch in batches] == [[0, 1, 2, 3], [4, 5, 6, 7]]


@pytest.mark.parametrize(
    ("session_count", "drop_last", "batch_count"),
    [(8, False, 2), (8, True, 2), (10, False, 3), (10, True, 2), (0, False, 0), (0, True, 0)],
)
def test_sampler_length_is_the_number_of_batches_it_yields(
    session_count: int, drop_last: bool, batch_count: int
) -> None:
    # Arrange
    sampler = SessionBatchSampler(range(session_count), batch_size=4, rng=np.random.default_rng(0), drop_last=drop_last)

    # Act
    length = len(sampler)

    # Assert
    assert length == batch_count == len(list(sampler))
