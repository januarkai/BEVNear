from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import load_dataset_config  # noqa: E402
from utils.data import inspect_dataset_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate dataset manifests for the YOLO26 multi-task training scaffold.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "config" / "datasets" / "public_multitask.yaml",
        help="Dataset configuration file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_config = load_dataset_config(args.dataset)
    report = inspect_dataset_config(dataset_config, Path(dataset_config["project_root"]))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
