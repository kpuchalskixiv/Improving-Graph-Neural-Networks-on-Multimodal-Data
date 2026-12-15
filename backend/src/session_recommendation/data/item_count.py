from collections.abc import Iterator

from session_recommendation.data.sessions import SessionSplit


def item_count(*splits: SessionSplit) -> int:
    """Number of item ids including padding id 0: the largest id seen plus one."""
    largest_per_split = [_largest_item_id(split) for split in splits if len(split)]
    if not largest_per_split:
        raise ValueError("cannot count items without any session")
    return max(largest_per_split) + 1


def _largest_item_id(split: SessionSplit) -> int:
    return max(max(_item_ids(split)), 0)


def _item_ids(split: SessionSplit) -> Iterator[int]:
    yield from split.targets
    for session in split.sessions:
        yield from session
