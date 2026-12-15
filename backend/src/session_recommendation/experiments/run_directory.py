from dataclasses import dataclass
from pathlib import Path

_RUNS_DIR = "runs"
_CONFIG_FILE = "config.json"
_LEGACY_FILE = "legacy.json"
_CHECKPOINTS_DIR = "checkpoints"
_CHECKPOINT_SUFFIX = ".ckpt"


@dataclass(frozen=True, slots=True)
class RunDirectory:
    """`<outputs>/runs/<run_id>/`, holding `config.json` and `checkpoints/`."""

    path: Path

    @property
    def run_id(self) -> str:
        return self.path.name

    @property
    def config_file(self) -> Path:
        return self.path / _CONFIG_FILE

    @property
    def legacy_file(self) -> Path:
        """Written by the `legacy` entry points to describe what `config.json` alone cannot."""
        return self.path / _LEGACY_FILE

    @property
    def checkpoints_dir(self) -> Path:
        return self.path / _CHECKPOINTS_DIR

    def best_checkpoint(self) -> Path:
        """The checkpoint training kept, which is the only one because it keeps just the best.

        Raises FileNotFoundError when there is not exactly one.
        """
        checkpoints = sorted(self.checkpoints_dir.glob(f"*{_CHECKPOINT_SUFFIX}"))
        if len(checkpoints) != 1:
            raise FileNotFoundError(f"expected one checkpoint in {self.checkpoints_dir}, found {len(checkpoints)}")
        return checkpoints[0]


def run_directory_for(outputs_dir: Path, run_id: str) -> RunDirectory:
    return RunDirectory(outputs_dir / _RUNS_DIR / run_id)


def resolve_run_directory(reference: str, outputs_dir: Path) -> RunDirectory:
    """`reference` is a run directory path, or a run id under `<outputs_dir>/runs/`."""
    as_path = Path(reference)
    if as_path.is_dir():
        return RunDirectory(as_path)
    return run_directory_for(outputs_dir, reference)
