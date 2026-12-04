import csv
import logging
import pickle
from calendar import timegm
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from enum import Enum
from operator import itemgetter
from pathlib import Path
from time import strptime
from typing import TextIO

logger = logging.getLogger(__name__)

MINIMUM_ITEM_CLICK_COUNT = 5
SECONDS_PER_DAY = 86400

_ITEM_FIELD = "item_id"
_SESSION_FIELD = "session_id"
_DELIMITED_FIELDNAMES = ["session_id", "userId", "item_id", "timeframe", "eventdate"]


def _parse_calendar_day(text: str) -> int:
    return timegm(strptime(text, "%Y-%m-%d"))


def _parse_iso_timestamp(text: str) -> int:
    return timegm(strptime(text[:19], "%Y-%m-%dT%H:%M:%S"))


class ClickLogFormat(Enum):
    SAMPLE = "sample"
    DIGINETICA = "diginetica"
    YOOCHOOSE = "yoochoose"
    OTTO_RECSYS = "otto-recsys"

    @property
    def has_click_order_field(self) -> bool:
        """Whether clicks carry a `timeframe` that orders them within a session."""
        return self in (ClickLogFormat.SAMPLE, ClickLogFormat.DIGINETICA)

    @property
    def test_window_days(self) -> int:
        return 1 if self is ClickLogFormat.YOOCHOOSE else 7

    @property
    def delimiter(self) -> str:
        return ";" if self.has_click_order_field else ","

    @property
    def date_field(self) -> str:
        return "eventdate" if self.has_click_order_field else "timestamp"

    @property
    def parse_date(self) -> Callable[[str], int]:
        if self is ClickLogFormat.YOOCHOOSE:
            return _parse_iso_timestamp
        if self is ClickLogFormat.OTTO_RECSYS:
            return int
        return _parse_calendar_day


@dataclass(frozen=True, slots=True)
class ClickLog:
    """Clicks per session, in click order, and the date of each session's last click in epoch seconds."""

    clicks: dict[str, list[str]]
    dates: dict[str, int]


@dataclass(frozen=True, slots=True)
class NumberedSessions:
    """Sessions whose items are renumbered from 1; `session_ids[i]` names `sequences[i]`."""

    session_ids: list[str]
    sequences: list[list[int]]


@dataclass(frozen=True, slots=True)
class PrefixExamples:
    """Every (prefix, next item) pair of a set of sessions, longest prefix first within a session.

    `session_indices[k]` is the position in the source sessions of the session that example k came from.
    """

    prefixes: list[list[int]]
    targets: list[int]
    session_indices: list[int]
    session_ids: list[str]


def read_click_log(source: Path, dataset: ClickLogFormat) -> ClickLog:
    """Read a click log whose rows of one session are contiguous.

    Raises ValueError for a malformed row or a log without clicks.
    """
    ordered_clicks: dict[str, list[tuple[int, str]]] = {}
    last_date_text: dict[str, str] = {}
    with source.open("r", newline="") as file:
        rows = _csv_rows(file, dataset)
        for click_index, row in enumerate(rows):
            session_id = row[_SESSION_FIELD]
            click_order = int(row["timeframe"]) if dataset.has_click_order_field else click_index
            ordered_clicks.setdefault(session_id, []).append((click_order, row[_ITEM_FIELD]))
            last_date_text[session_id] = row[dataset.date_field]
    if not ordered_clicks:
        raise ValueError(f"No clicks in {source}")
    clicks = {
        session_id: [item for _, item in sorted(session_clicks, key=itemgetter(0))]
        for session_id, session_clicks in ordered_clicks.items()
    }
    dates = {session_id: dataset.parse_date(text) for session_id, text in last_date_text.items()}
    logger.info("Read %d clicks in %d sessions from %s", sum(map(len, clicks.values())), len(clicks), source)
    return ClickLog(clicks=clicks, dates=dates)


def _csv_rows(file: TextIO, dataset: ClickLogFormat) -> Iterator[dict[str, str]]:
    if not dataset.has_click_order_field:
        reader = csv.DictReader(file, delimiter=dataset.delimiter)
        missing = {_SESSION_FIELD, _ITEM_FIELD, dataset.date_field}.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Header lacks columns {sorted(missing)}")
        yield from _complete_rows(reader)
        return
    rows = _complete_rows(csv.DictReader(file, delimiter=dataset.delimiter, fieldnames=_DELIMITED_FIELDNAMES))
    first_row = next(rows, None)
    if first_row is None:
        return
    if first_row["timeframe"].isdigit():
        yield first_row
    yield from rows


def _complete_rows(reader: csv.DictReader[str]) -> Iterator[dict[str, str]]:
    for row in reader:
        if None in row.values() or None in row:
            raise ValueError(f"Malformed row {reader.line_num}: {row}")
        yield row  # pyright: ignore[reportReturnType]


def filter_click_log(log: ClickLog, minimum_item_click_count: int = MINIMUM_ITEM_CLICK_COUNT) -> ClickLog:
    """Drop one-click sessions, then rare items, then sessions left with one click.

    Rare items are those clicked fewer than `minimum_item_click_count` times.

    Item counts are taken once, after the one-click sessions are gone.
    """
    multi_click_sessions = {session_id: items for session_id, items in log.clicks.items() if len(items) > 1}
    item_click_counts: dict[str, int] = {}
    for items in multi_click_sessions.values():
        for item in items:
            item_click_counts[item] = item_click_counts.get(item, 0) + 1
    frequent_clicks = {
        session_id: [item for item in items if item_click_counts[item] >= minimum_item_click_count]
        for session_id, items in multi_click_sessions.items()
    }
    kept_clicks = {session_id: items for session_id, items in frequent_clicks.items() if len(items) >= 2}
    return ClickLog(clicks=kept_clicks, dates={session_id: log.dates[session_id] for session_id in kept_clicks})


def split_session_ids_by_date(log: ClickLog, test_window_days: int) -> tuple[list[str], list[str]]:
    """Return (train, test) session ids, each oldest first.

    Test sessions end after `latest date - test_window_days`, train sessions before it; sessions
    ending exactly on that boundary are in neither.
    """
    if not log.dates:
        raise ValueError("Cannot split an empty click log")
    split_date = max(log.dates.values()) - SECONDS_PER_DAY * test_window_days
    by_date = sorted(log.dates.items(), key=itemgetter(1))
    train_ids = [session_id for session_id, date in by_date if date < split_date]
    test_ids = [session_id for session_id, date in by_date if date > split_date]
    return train_ids, test_ids


def renumber_items(
    log: ClickLog, train_ids: Sequence[str], test_ids: Sequence[str]
) -> tuple[NumberedSessions, NumberedSessions]:
    """Number items from 1 in order of first appearance in the train sessions.

    Test items unseen in train are dropped, and test sessions left with fewer than two items are dropped.
    """
    item_numbers: dict[str, int] = {}
    train_sequences = []
    for session_id in train_ids:
        for item in log.clicks[session_id]:
            item_numbers.setdefault(item, len(item_numbers) + 1)
        train_sequences.append([item_numbers[item] for item in log.clicks[session_id]])
    kept_train = [
        (session_id, sequence)
        for session_id, sequence in zip(train_ids, train_sequences, strict=True)
        if len(sequence) >= 2
    ]

    test_sequences = [
        [item_numbers[item] for item in log.clicks[session_id] if item in item_numbers] for session_id in test_ids
    ]
    kept_test = [
        (session_id, sequence)
        for session_id, sequence in zip(test_ids, test_sequences, strict=True)
        if len(sequence) >= 2
    ]
    return _numbered(kept_train), _numbered(kept_test)


def _numbered(sessions: Sequence[tuple[str, list[int]]]) -> NumberedSessions:
    return NumberedSessions(
        session_ids=[session_id for session_id, _ in sessions], sequences=[sequence for _, sequence in sessions]
    )


def expand_to_prefix_examples(sessions: NumberedSessions) -> PrefixExamples:
    prefixes: list[list[int]] = []
    targets: list[int] = []
    session_indices: list[int] = []
    session_ids: list[str] = []
    for index, (session_id, sequence) in enumerate(zip(sessions.session_ids, sessions.sequences, strict=True)):
        for distance_from_end in range(1, len(sequence)):
            prefixes.append(sequence[:-distance_from_end])
            targets.append(sequence[-distance_from_end])
            session_indices.append(index)
            session_ids.append(session_id)
    return PrefixExamples(prefixes, targets, session_indices, session_ids)


def preprocess_click_log(
    source: Path, dataset: ClickLogFormat, output_dir: Path, latest_training_share_denominator: int = 1
) -> None:
    """Write `train.txt`, `test.txt` and `all_train_seq.txt` for a click log into `output_dir`.

    With `latest_training_share_denominator` of n > 1 only the latest 1/n of the train examples, and
    the sessions from the first of them on, are kept; the test split is unchanged. Yoochoose is
    conventionally used as the 1/4 and 1/64 fractions, produced by two calls with different output
    directories.
    """
    if latest_training_share_denominator < 1:
        raise ValueError(
            f"latest_training_share_denominator must be at least 1, got {latest_training_share_denominator}"
        )
    log = filter_click_log(read_click_log(source, dataset))
    train_ids, test_ids = split_session_ids_by_date(log, dataset.test_window_days)
    train_sessions, test_sessions = renumber_items(log, train_ids, test_ids)
    train_examples = expand_to_prefix_examples(train_sessions)
    test_examples = expand_to_prefix_examples(test_sessions)
    logger.info(
        "Train: %d sessions, %d examples. Test: %d sessions, %d examples",
        len(train_sessions.sequences),
        len(train_examples.targets),
        len(test_sessions.sequences),
        len(test_examples.targets),
    )

    example_count = len(train_examples.targets)
    kept_example_count = example_count // latest_training_share_denominator
    if latest_training_share_denominator > 1 and kept_example_count == 0:
        raise ValueError(
            f"{example_count} train examples are too few for a 1/{latest_training_share_denominator} share"
        )
    first_kept_example = example_count - kept_example_count
    first_kept_session = (
        train_examples.session_indices[first_kept_example] if latest_training_share_denominator > 1 else 0
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    _dump(
        (train_examples.prefixes[first_kept_example:], train_examples.targets[first_kept_example:]),
        output_dir / "train.txt",
    )
    _dump(
        (test_examples.prefixes, test_examples.targets, test_examples.session_ids, test_sessions.session_ids),
        output_dir / "test.txt",
    )
    _dump(train_sessions.sequences[first_kept_session:], output_dir / "all_train_seq.txt")


def _dump(value: object, path: Path) -> None:
    with path.open("wb") as file:
        pickle.dump(value, file)
