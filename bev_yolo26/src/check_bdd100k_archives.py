from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import load_dataset_config  # noqa: E402
from utils.public_datasets import inspect_bdd100k_archives  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify official BDD100K archive checksums before extraction.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "config" / "datasets" / "public_multitask.yaml",
        help="Dataset configuration file.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail when required BDD100K archives are missing or when unknown archives are present.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_config = load_dataset_config(args.dataset)
    bdd100k_config = (dataset_config.get("public_sources") or {}).get("bdd100k")
    if not bdd100k_config:
        raise SystemExit("The dataset config does not define a bdd100k public source.")

    report = inspect_bdd100k_archives(
        project_root=Path(dataset_config["project_root"]),
        source_config=bdd100k_config,
    )
    print(json.dumps(report, indent=2))

    if not args.strict:
        return

    if not report.get("enabled"):
        raise SystemExit("BDD100K is disabled in the dataset config.")
    if not report.get("root_exists"):
        raise SystemExit("BDD100K root is missing.")

    problems = []
    missing_archive_components = report.get("missing_archive_components") or []
    if missing_archive_components:
        problems.append(
            "missing required archives for components: " + ", ".join(missing_archive_components)
        )
    unrecognized_archives = report.get("unrecognized_archives") or []
    if unrecognized_archives:
        problems.append(
            "unrecognized archives present: " + ", ".join(unrecognized_archives)
        )
    if problems:
        raise SystemExit("Archive verification failed: " + "; ".join(problems))


if __name__ == "__main__":
    main()