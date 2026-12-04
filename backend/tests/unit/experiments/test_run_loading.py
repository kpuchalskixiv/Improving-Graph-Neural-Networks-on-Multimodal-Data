import pytest

from session_recommendation.experiments.run_loading import select_run_folder_name

FOLDERS = [
    "run-20240101_000000-abc123",
    "run-20240102_000000-abc999",
    "offline-run-20240103_000000-abd111",
    "latest-run",
]


def test_run_folder_selection_matches_a_short_id_contained_in_one_name() -> None:
    # Act
    selected = select_run_folder_name("abd111", FOLDERS)

    # Assert
    assert selected == "offline-run-20240103_000000-abd111"


def test_run_folder_selection_matches_a_full_folder_name_exactly() -> None:
    # Act
    selected = select_run_folder_name("run-20240101_000000-abc123", FOLDERS)

    # Assert
    assert selected == "run-20240101_000000-abc123"


def test_run_folder_selection_rejects_no_match() -> None:
    # Act / Assert
    with pytest.raises(FileNotFoundError, match="zzz000"):
        select_run_folder_name("zzz000", FOLDERS)


def test_run_folder_selection_rejects_several_matches() -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="abc123.*abc999|abc999.*abc123"):
        select_run_folder_name("abc", FOLDERS)
