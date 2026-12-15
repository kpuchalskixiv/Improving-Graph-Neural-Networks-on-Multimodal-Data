import numpy as np

from session_recommendation.data.sessions import SessionSplit
from session_recommendation.data.validation import split_validation


def _split(size: int) -> SessionSplit:
    return SessionSplit(sessions=[[index + 1] for index in range(size)], targets=[index + 1 for index in range(size)])


def test_split_validation_sizes_follow_rounded_portion() -> None:
    # Arrange
    split = _split(10)

    # Act
    train, validation = split_validation(split, 0.25, np.random.default_rng(0))

    # Assert
    assert (len(train), len(validation)) == (8, 2)


def test_split_validation_parts_are_disjoint_and_cover_all_sessions() -> None:
    # Arrange
    split = _split(20)

    # Act
    train, validation = split_validation(split, 0.3, np.random.default_rng(0))

    # Assert
    train_ids = {session[0] for session in train.sessions}
    validation_ids = {session[0] for session in validation.sessions}
    assert train_ids.isdisjoint(validation_ids)
    assert train_ids | validation_ids == set(range(1, 21))


def test_split_validation_keeps_targets_aligned_with_sessions() -> None:
    # Arrange
    split = _split(20)

    # Act
    train, validation = split_validation(split, 0.3, np.random.default_rng(1))

    # Assert
    for part in (train, validation):
        assert [session[0] for session in part.sessions] == list(part.targets)


def test_split_validation_is_repeatable_under_same_seed() -> None:
    # Arrange
    split = _split(20)

    # Act
    first = split_validation(split, 0.3, np.random.default_rng(5))
    second = split_validation(split, 0.3, np.random.default_rng(5))

    # Assert
    assert first == second
