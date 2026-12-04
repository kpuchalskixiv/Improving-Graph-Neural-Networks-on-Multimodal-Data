import pickle
from pathlib import Path

import pytest

from session_recommendation.data.split_loading import SplitName, load_split

pytestmark = pytest.mark.integration


def _write_split(directory: Path, split_name: SplitName, contents: object) -> None:
    with (directory / f"{split_name.value}.txt").open("wb") as split_file:
        pickle.dump(contents, split_file)


@pytest.mark.parametrize("split_name", list(SplitName))
def test_load_split_reads_pickled_sessions_and_targets(tmp_path: Path, split_name: SplitName) -> None:
    # Arrange
    sessions = [[1, 2, 3], [4, 5]]
    targets = [4, 6]
    _write_split(tmp_path, split_name, (sessions, targets))

    # Act
    split = load_split(tmp_path, split_name)

    # Assert
    assert list(split.sessions) == sessions
    assert list(split.targets) == targets


def test_load_split_reads_preprocessed_test_split_with_session_ids(tmp_path: Path) -> None:
    # Arrange
    sessions = [[1, 2, 3], [1, 2]]
    targets = [4, 3]
    _write_split(tmp_path, SplitName.TEST, (sessions, targets, ["s1", "s1"], ["s1"]))

    # Act
    split = load_split(tmp_path, SplitName.TEST)

    # Assert
    assert list(split.sessions) == sessions
    assert list(split.targets) == targets


@pytest.mark.parametrize(
    ("split_name", "contents"),
    [
        (SplitName.TRAIN, ([[1, 2]], [3], ["s1"], ["s1"])),
        (SplitName.TEST, ([[1, 2]],)),
        (SplitName.TEST, [[[1, 2]], [3]]),
    ],
)
def test_load_split_rejects_an_unexpected_shape(tmp_path: Path, split_name: SplitName, contents: object) -> None:
    # Arrange
    _write_split(tmp_path, split_name, contents)

    # Act
    with pytest.raises(ValueError, match="must hold") as error:
        load_split(tmp_path, split_name)

    # Assert
    assert f"{split_name.value}.txt" in str(error.value)
