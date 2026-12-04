from pathlib import Path

import pytest

from session_recommendation.data.item_categories import read_item_categories

pytestmark = pytest.mark.integration


def test_read_item_categories_indexes_categories_by_item_id(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "items.csv"
    path.write_text(",item_number,category\n0,3,shoes\n1,1,hats\n2,2,shoes\n")

    # Act
    categories = read_item_categories(path, item_count=4)

    # Assert
    assert categories[1:].tolist() == ["hats", "shoes", "shoes"]


@pytest.mark.parametrize("rows", ["0,1,hats\n", "0,1,hats\n1,2,shoes\n2,2,shoes\n", "0,1,hats\n1,4,shoes\n"])
def test_read_item_categories_rejects_a_file_not_covering_each_item_once(tmp_path: Path, rows: str) -> None:
    # Arrange
    path = tmp_path / "items.csv"
    path.write_text(",item_number,category\n" + rows)

    # Act
    with pytest.raises(ValueError, match="exactly once") as error:
        read_item_categories(path, item_count=3)

    # Assert
    assert str(path) in str(error.value)
