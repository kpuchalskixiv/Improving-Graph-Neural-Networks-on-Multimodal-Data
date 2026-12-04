from collections.abc import Iterator, Sized

import numpy as np
from torch.utils.data import Sampler


class SessionBatchSampler(Sampler[np.ndarray]):
    """Yields numpy index arrays; use as `DataLoader(sampler=..., batch_size=None)`."""

    def __init__(
        self,
        dataset: Sized,
        batch_size: int,
        rng: np.random.Generator,
        shuffle: bool = False,
        drop_last: bool = False,
    ) -> None:
        self._dataset = dataset
        self._batch_size = batch_size
        self._rng = rng
        self._shuffle = shuffle
        self._drop_last = drop_last

    def __len__(self) -> int:
        """The number of batches, which a DataLoader with `batch_size=None` reports as its length."""
        full_batches, remainder = divmod(len(self._dataset), self._batch_size)
        return full_batches + (1 if remainder and not self._drop_last else 0)

    def __iter__(self) -> Iterator[np.ndarray]:
        order = np.arange(len(self._dataset))
        if self._shuffle:
            self._rng.shuffle(order)
        for start in range(0, len(order), self._batch_size):
            batch = order[start : start + self._batch_size]
            if len(batch) < self._batch_size and self._drop_last:
                return
            yield batch
