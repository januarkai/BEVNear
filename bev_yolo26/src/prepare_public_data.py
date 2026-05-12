from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import load_dataset_config  # noqa: E402
from utils.public_datasets import build_public_manifests  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build unified manifests from the configured public road-scene datasets.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "config" / "datasets" / "public_multitask.yaml",
        help="Dataset configuration file.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Inspect the configured public dataset roots without writing manifests.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if enabled public dataset inputs are missing.",
    )
    parser.add_argument(
        "--extract-archives",
        action="store_true",
        help="Recognize official BDD100K archives by checksum and extract them into the configured root.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_config = load_dataset_config(args.dataset)
    report = build_public_manifests(
        dataset_config,
        project_root=Path(dataset_config["project_root"]),
        check_only=args.check_only,
        strict=args.strict,
        extract_archives=args.extract_archives,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
