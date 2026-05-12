from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import load_experiment_config  # noqa: E402
from utils.trainer import StrategyTrainer  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the YOLO26 multi-task model using the project strategy config.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "experiments" / "yolo26s_multitask.yaml",
        help="Experiment configuration file (all training parameters live here).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and build the pipeline without starting optimization.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment_config = load_experiment_config(experiment_path=args.config)
    trainer = StrategyTrainer(config=experiment_config, dry_run=args.dry_run)
    trainer.run()


if __name__ == "__main__":
    main()