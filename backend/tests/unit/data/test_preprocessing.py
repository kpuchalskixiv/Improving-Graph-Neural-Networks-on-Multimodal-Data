import pytest

from session_recommendation.data.preprocessing import (
    ClickLog,
    NumberedSessions,
    expand_to_prefix_examples,
    filter_click_log,
    renumber_items,
    split_session_ids_by_date,
)

DAY = 86400


def test_filter_drops_one_click_sessions_and_rare_items() -> None:
    # Arrange
    log = ClickLog(
        clicks={"a": ["x", "y", "rare"], "b": ["x", "y"], "c": ["x"], "d": ["q", "x"]},
        dates={"a": 1, "b": 2, "c": 3, "d": 4},
    )

    # Act
    filtered = filter_click_log(log, minimum_item_click_count=2)

    # Assert
    assert filtered.clicks == {"a": ["x", "y"], "b": ["x", "y"]}
    assert filtered.dates == {"a": 1, "b": 2}


def test_filter_counts_items_only_in_sessions_with_several_clicks() -> None:
    # Arrange
    log = ClickLog(
        clicks={"a": ["x", "y"], "b": ["x", "y"], "c": ["x"], "d": ["x"]}, dates={"a": 1, "b": 2, "c": 3, "d": 4}
    )

    # Act
    filtered = filter_click_log(log, minimum_item_click_count=3)

    # Assert
    assert filtered.clicks == {}


def test_split_puts_last_window_in_test_and_drops_boundary_sessions() -> None:
    # Arrange
    log = ClickLog(
        clicks={},
        dates={"late": 10 * DAY, "boundary": 3 * DAY, "early": DAY, "mid_late": 5 * DAY, "early2": 0},
    )

    # Act
    train_ids, test_ids = split_session_ids_by_date(log, test_window_days=7)

    # Assert
    assert train_ids == ["early2", "early"]
    assert test_ids == ["mid_late", "late"]


def test_split_rejects_an_empty_click_log() -> None:
    # Arrange
    log = ClickLog(clicks={}, dates={})

    # Act / Assert
    with pytest.raises(ValueError, match="empty click log"):
        split_session_ids_by_date(log, test_window_days=7)


def test_renumber_follows_first_appearance_in_train_and_drops_unseen_test_items() -> None:
    # Arrange
    log = ClickLog(
        clicks={"t1": ["b", "a", "b"], "t2": ["c", "a"], "s1": ["a", "zzz", "c"], "s2": ["zzz", "c"]},
        dates={},
    )

    # Act
    train, test = renumber_items(log, ["t1", "t2"], ["s1", "s2"])

    # Assert
    assert train == NumberedSessions(["t1", "t2"], [[1, 2, 1], [3, 2]])
    assert test == NumberedSessions(["s1"], [[2, 3]])


def test_expand_yields_every_prefix_with_next_item_longest_first() -> None:
    # Arrange
    sessions = NumberedSessions(["s", "u"], [[1, 2, 3], [4, 5]])

    # Act
    examples = expand_to_prefix_examples(sessions)

    # Assert
    assert examples.prefixes == [[1, 2], [1], [4]]
    assert examples.targets == [3, 2, 5]
    assert examples.session_indices == [0, 0, 1]
    assert examples.session_ids == ["s", "s", "u"]
