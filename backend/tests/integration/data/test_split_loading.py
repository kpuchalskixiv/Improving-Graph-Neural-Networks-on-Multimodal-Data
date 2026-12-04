import pickle
from pathlib import Path

import pytest

from session_recommendation.data.split_loading import SplitName, load_split

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("split_name", list(SplitName))
def test_load_split_reads_pickled_sessions_and_targets(tmp_path: Path, split_name: SplitName) -> None:
    # Arrange
    sessions = [[1, 2, 3], [4, 5]]
    targets = [4, 6]
    with (tmp_path / f"{split_name.value}.txt").open("wb") as split_file:
        pickle.dump((sessions, targets), split_file)

    # Act
    split = load_split(tmp_path, split_name)

    # Assert
    assert list(split.sessions) == sessions
    assert list(split.targets) == targets
