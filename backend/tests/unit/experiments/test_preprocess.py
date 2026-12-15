import pytest

from session_recommendation.data.preprocessing import ClickLogFormat
from session_recommendation.experiments.preprocess import output_datasets


@pytest.mark.parametrize(
    ("click_log_format", "datasets"),
    [
        (ClickLogFormat.YOOCHOOSE, {"yoochoose1_4": 4, "yoochoose1_64": 64}),
        (ClickLogFormat.DIGINETICA, {"diginetica": 1}),
        (ClickLogFormat.SAMPLE, {"sample": 1}),
        (ClickLogFormat.OTTO_RECSYS, {"otto-recsys": 1}),
    ],
)
def test_output_datasets_name_each_folder_with_its_training_share(
    click_log_format: ClickLogFormat, datasets: dict[str, int]
) -> None:
    # Arrange
    log_format = click_log_format

    # Act
    result = output_datasets(log_format)

    # Assert
    assert result == datasets
