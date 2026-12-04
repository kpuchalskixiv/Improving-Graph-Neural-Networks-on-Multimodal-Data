from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SessionSplit:
    """Sessions of one dataset split and the item that followed each.

    Item ids start at 1; id 0 is reserved for padding. `targets[i]` is the item
    clicked right after `sessions[i]`.
    """

    sessions: Sequence[Sequence[int]]
    targets: Sequence[int]

    def __post_init__(self) -> None:
        if len(self.sessions) != len(self.targets):
            raise ValueError(f"{len(self.sessions)} sessions but {len(self.targets)} targets")

    def __len__(self) -> int:
        return len(self.sessions)
