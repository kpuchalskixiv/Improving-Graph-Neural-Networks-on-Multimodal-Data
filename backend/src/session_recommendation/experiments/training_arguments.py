import argparse
from collections.abc import Sequence
from enum import Enum
from pathlib import Path

from session_recommendation.experiments.run_config import (
    DataConfig,
    EnrichmentConfig,
    ModelName,
    TrainingRunConfig,
)
from session_recommendation.models.config import RecommenderConfig
from session_recommendation.models.weight_init import WeightInit
from session_recommendation.paths import DATASETS_DIR, OUTPUTS_DIR
from session_recommendation.training.module import LearningRateSchedule, OptimizationConfig
from session_recommendation.training.trainer import TrackingConfig


class Tracking(Enum):
    WANDB = "wandb"
    OFF = "off"


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    """The arguments every training entry point takes; defaults are the thesis defaults."""
    parser.add_argument("--model", choices=[model.value for model in ModelName], default=ModelName.SRGNN.value)
    parser.add_argument("--dataset", default="sample", help="dataset name, the folder under the datasets directory")
    parser.add_argument("--dataset-dir", type=Path, help="defaults to <datasets>/<dataset>")
    parser.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--accelerator", choices=["auto", "cpu", "gpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--hidden-size", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    parser.add_argument("--lr-dc", type=float, default=0.1, help="learning rate decay factor")
    parser.add_argument("--lr-dc-step", type=int, default=3, help="epochs between decays, or plateau patience")
    parser.add_argument("--lr-milestones", type=int, nargs="+", default=[2, 5, 8], help="multistep decay epochs")
    parser.add_argument(
        "--lr-scheduler",
        choices=[schedule.value for schedule in LearningRateSchedule],
        default=LearningRateSchedule.STEP.value,
    )
    parser.add_argument("--l2", type=float, default=1e-5, help="L2 penalty (Adam weight decay)")
    parser.add_argument("--step", type=int, default=1, help="gated graph propagation steps")
    parser.add_argument("--patience", type=int, default=10, help="epochs without a better val_hit before stopping")
    parser.add_argument("--nonhybrid", action="store_true", help="use only the global preference to predict")
    parser.add_argument("--valid-portion", type=float, default=0.1, help="share of train held out for validation")
    parser.add_argument(
        "--weight-init", choices=[weight_init.value for weight_init in WeightInit], default=WeightInit.NORMAL.value
    )
    parser.add_argument(
        "--unfreeze-epoch", type=int, default=0, help="epoch that unfreezes the item embeddings; 0 never freezes"
    )
    parser.add_argument("--tracking", choices=[tracking.value for tracking in Tracking], default=Tracking.OFF.value)
    parser.add_argument("--wandb-project", help="required with --tracking wandb")
    parser.add_argument("--wandb-entity", help="required with --tracking wandb")


def parse_training_arguments(parser: argparse.ArgumentParser, argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse, then exit through `parser.error` on combinations argparse cannot check."""
    arguments = parser.parse_args(argv)
    if arguments.lr_dc_step >= arguments.patience:
        parser.error("--lr-dc-step must be smaller than --patience, or early stopping comes before any decay")
    is_tracked = Tracking(arguments.tracking) is Tracking.WANDB
    if is_tracked and not (arguments.wandb_project and arguments.wandb_entity):
        parser.error("--tracking wandb needs --wandb-project and --wandb-entity")
    return arguments


def dataset_dir(arguments: argparse.Namespace) -> Path:
    given_dir = arguments.dataset_dir if arguments.dataset_dir is not None else DATASETS_DIR / arguments.dataset
    return given_dir.resolve()


def training_run_config(
    arguments: argparse.Namespace, item_count: int, enrichment: EnrichmentConfig | None
) -> TrainingRunConfig:
    return TrainingRunConfig(
        model=ModelName(arguments.model),
        recommender=RecommenderConfig(
            hidden_size=arguments.hidden_size,
            propagation_steps=arguments.step,
            hybrid=not arguments.nonhybrid,
            weight_init=WeightInit(arguments.weight_init),
        ),
        item_count=item_count,
        data=DataConfig(
            dataset=arguments.dataset,
            dataset_dir=dataset_dir(arguments),
            batch_size=arguments.batch_size,
            validation_portion=arguments.valid_portion,
        ),
        optimization=OptimizationConfig(
            learning_rate=arguments.lr,
            weight_decay=arguments.l2,
            schedule=LearningRateSchedule(arguments.lr_scheduler),
            decay_factor=arguments.lr_dc,
            decay_step=arguments.lr_dc_step,
            milestones=tuple(arguments.lr_milestones),
            unfreeze_epoch=arguments.unfreeze_epoch,
        ),
        max_epochs=arguments.epochs,
        patience=arguments.patience,
        seed=arguments.seed,
        tracking=_tracking_config(arguments),
        enrichment=enrichment,
    )


def _tracking_config(arguments: argparse.Namespace) -> TrackingConfig | None:
    if Tracking(arguments.tracking) is Tracking.OFF:
        return None
    return TrackingConfig(project=arguments.wandb_project, entity=arguments.wandb_entity)
