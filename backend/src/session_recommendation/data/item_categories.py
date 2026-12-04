from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

_ITEM_COLUMN = "item_number"
_CATEGORY_COLUMN = "category"


def read_item_categories(path: Path, item_count: int) -> NDArray[np.generic]:
    """Read the thesis `items.csv`: one row per item with its `item_number` and `category`.

    Returns the categories indexed by item id. Row 0, the padding item, holds a
    placeholder. Raises ValueError unless items 1..item_count-1 appear exactly once.
    """
    table = pd.read_csv(path)
    item_ids = table[_ITEM_COLUMN].to_numpy()
    if not np.array_equal(np.sort(item_ids), np.arange(1, item_count)):
        raise ValueError(f"{path} must list each item 1..{item_count - 1} exactly once")
    categories = table[_CATEGORY_COLUMN].to_numpy()
    by_item = np.zeros(item_count, dtype=categories.dtype)
    by_item[item_ids] = categories
    return by_item
