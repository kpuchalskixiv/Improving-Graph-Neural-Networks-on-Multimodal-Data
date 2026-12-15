from pathlib import Path

import pytest

from session_recommendation.experiments.run_loading import reject_gm_gnn_run, select_run_folder_name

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


def test_a_gm_gnn_run_is_rejected_with_a_pointer_to_the_legacy_loader() -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="session_recommendation.legacy.gm_gnn"):
        reject_gm_gnn_run({"experiment": "gm_gnn", "knowledge": "/k"}, Path("/outputs/runs/abc"))


def test_other_legacy_runs_are_not_rejected() -> None:
    # Act / Assert
    reject_gm_gnn_run({"experiment": "switch_case"}, Path("/outputs/runs/abc"))
