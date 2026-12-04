import pytest

from session_recommendation.data.item_count import item_count
from session_recommendation.data.sessions import SessionSplit


def test_item_count_is_largest_id_plus_one_across_splits() -> None:
    # Arrange
    train = SessionSplit(sessions=[[1, 2], [3]], targets=[2, 4])
    test = SessionSplit(sessions=[[1, 9]], targets=[5])

    # Act
    count = item_count(train, test)

    # Assert
    assert count == 10


def test_item_count_considers_targets() -> None:
    # Arrange
    split = SessionSplit(sessions=[[1, 2]], targets=[7])

    # Act
    count = item_count(split)

    # Assert
    assert count == 8


def test_item_count_rejects_empty_input() -> None:
    # Arrange
    empty = SessionSplit(sessions=[], targets=[])

    # Act / Assert
    with pytest.raises(ValueError, match="without any session"):
        item_count(empty)
