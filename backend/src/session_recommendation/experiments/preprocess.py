"""Turn a raw click log into the pickled train and test splits the training entry points read."""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from session_recommendation.data.preprocessing import ClickLogFormat, preprocess_click_log
from session_recommendation.paths import DATASETS_DIR

# Yoochoose is used as its latest 1/4 and 1/64 of training examples, under the thesis dataset names.
_YOOCHOOSE_SHARE_DENOMINATORS = {"yoochoose1_4": 4, "yoochoose1_64": 64}


def output_datasets(click_log_format: ClickLogFormat) -> dict[str, int]:
    """The dataset folders to write, each with the denominator of the latest training share it keeps."""
    if click_log_format is ClickLogFormat.YOOCHOOSE:
        return dict(_YOOCHOOSE_SHARE_DENOMINATORS)
    return {click_log_format.value: 1}


def parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=[log_format.value for log_format in ClickLogFormat])
    parser.add_argument("--source", type=Path, required=True, help="the raw click log CSV")
    parser.add_argument("--datasets-dir", type=Path, default=DATASETS_DIR, help="writes <datasets-dir>/<dataset>/")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    arguments = parse_arguments(argv)
    click_log_format = ClickLogFormat(arguments.dataset)
    for dataset, share_denominator in output_datasets(click_log_format).items():
        preprocess_click_log(arguments.source, click_log_format, arguments.datasets_dir / dataset, share_denominator)


if __name__ == "__main__":
    main()
