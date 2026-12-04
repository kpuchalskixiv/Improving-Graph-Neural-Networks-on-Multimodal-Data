import pickle
from pathlib import Path

import pytest

from session_recommendation.data.preprocessing import ClickLogFormat, preprocess_click_log, read_click_log

pytestmark = pytest.mark.integration

DAY_SECONDS = 86400


def _load(path: Path) -> object:
    with path.open("rb") as file:
        return pickle.load(file)


def _write_sample_log(path: Path) -> None:
    rows = []
    for session, day, items in [(1, 1, "AB"), (2, 2, "BA"), (3, 3, "AB"), (4, 20, "BAC"), (5, 21, "BA")]:
        for position, item in enumerate(items):
            rows.append(f"{session};NA;{item};{(position + 1) * 100};2016-05-{day:02d}")
    path.write_text("\n".join(rows) + "\n")


def test_read_orders_clicks_by_timeframe_and_accepts_header(tmp_path: Path) -> None:
    # Arrange
    source = tmp_path / "clicks.csv"
    source.write_text(
        "session_id;userId;item_id;timeframe;eventdate\n"
        "1;NA;A;300;2016-05-01\n1;NA;B;100;2016-05-01\n1;NA;C;200;2016-05-02\n2;NA;A;100;2016-05-03\n"
    )

    # Act
    log = read_click_log(source, ClickLogFormat.SAMPLE)

    # Assert
    assert log.clicks == {"1": ["B", "C", "A"], "2": ["A"]}
    assert log.dates["1"] == 1462147200
    assert log.dates["2"] - log.dates["1"] == DAY_SECONDS


def test_read_yoochoose_keeps_file_order_and_parses_iso_timestamps(tmp_path: Path) -> None:
    # Arrange
    source = tmp_path / "yoochoose.csv"
    source.write_text(
        "session_id,timestamp,item_id\n1,2014-04-07T10:51:09.277Z,9\n1,2014-04-07T10:54:09.868Z,3\n2,2014-04-08T10:00:00.000Z,9\n"
    )

    # Act
    log = read_click_log(source, ClickLogFormat.YOOCHOOSE)

    # Assert
    assert log.clicks == {"1": ["9", "3"], "2": ["9"]}
    assert log.dates["2"] - log.dates["1"] == DAY_SECONDS - (54 * 60 + 9)


def test_pipeline_writes_pickled_train_test_and_all_train_sequences(tmp_path: Path) -> None:
    # Arrange
    source = tmp_path / "clicks.csv"
    _write_sample_log(source)
    output_dir = tmp_path / "out"

    # Act
    preprocess_click_log(source, ClickLogFormat.SAMPLE, output_dir)

    # Assert
    # Items A, B each clicked 5 times, C once: C is dropped, leaving session 4 as [B, A]. Sessions 1-3 train, 4-5 test.
    assert _load(output_dir / "train.txt") == ([[1], [2], [1]], [2, 1, 2])
    assert _load(output_dir / "test.txt") == ([[2], [2]], [1, 1], ["4", "5"], ["4", "5"])
    assert _load(output_dir / "all_train_seq.txt") == [[1, 2], [2, 1], [1, 2]]


def test_latest_training_share_keeps_only_the_latest_examples_and_their_sessions(tmp_path: Path) -> None:
    # Arrange
    source = tmp_path / "clicks.csv"
    _write_sample_log(source)
    output_dir = tmp_path / "out"

    # Act
    preprocess_click_log(source, ClickLogFormat.SAMPLE, output_dir, latest_training_share_denominator=3)

    # Assert
    assert _load(output_dir / "train.txt") == ([[1]], [2])
    assert _load(output_dir / "all_train_seq.txt") == [[1, 2]]


@pytest.mark.parametrize(
    ("dataset", "content", "message"),
    [
        (ClickLogFormat.SAMPLE, "1;NA;A;100\n", "Malformed row"),
        (ClickLogFormat.SAMPLE, "1;NA;A;100;2016-05-01;extra\n", "Malformed row"),
        (ClickLogFormat.SAMPLE, "", "No clicks"),
        (ClickLogFormat.YOOCHOOSE, "session_id,timestamp\n1,2014-04-07T10:51:09Z\n", "lacks columns"),
        (ClickLogFormat.YOOCHOOSE, "session_id,timestamp,item_id\n1,2014-04-07T10:51:09Z\n", "Malformed row"),
        (ClickLogFormat.YOOCHOOSE, "session_id,timestamp,item_id\n", "No clicks"),
    ],
)
def test_read_rejects_malformed_or_empty_click_logs(
    tmp_path: Path, dataset: ClickLogFormat, content: str, message: str
) -> None:
    # Arrange
    source = tmp_path / "clicks.csv"
    source.write_text(content)

    # Act / Assert
    with pytest.raises(ValueError, match=message):
        read_click_log(source, dataset)
