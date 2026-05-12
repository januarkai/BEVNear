from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def load_yaml_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError(f"YAML file must contain a mapping: {path}")
    return config


def _resolve_path(project_root: Path, value: Any) -> str | None:
    if value in (None, ""):
        return None
    path = Path(value)
    if not path.is_absolute():
        path = project_root / path
    return str(path.resolve())


def _prepare_dataset_config(dataset: dict[str, Any], project_root: Path) -> dict[str, Any]:
    prepared = deepcopy(dataset)
    for key in ("train_manifest", "val_manifest", "test_manifest"):
        prepared[key] = _resolve_path(project_root, prepared.get(key))
    prepared["project_root"] = str(project_root)
    return prepared


def load_dataset_config(dataset_path: Path) -> dict[str, Any]:
    dataset_path = dataset_path.resolve()
    project_root = dataset_path.parents[2]
    dataset = load_yaml_config(dataset_path)
    if "labels" not in dataset:
        raise ValueError(f"Dataset config is missing labels: {dataset_path}")
    return _prepare_dataset_config(dataset, project_root)


def load_experiment_config(experiment_path: Path) -> dict[str, Any]:
    experiment_path = experiment_path.resolve()
    project_root = experiment_path.parents[2]
    experiment = load_yaml_config(experiment_path)

    for key in ("experiment", "runtime", "model", "training", "losses", "dataset", "output_dir"):
        if key not in experiment:
            raise ValueError(f"Experiment config is missing '{key}': {experiment_path}")
    if not experiment["training"].get("phases"):
        raise ValueError(f"Experiment config must define training.phases: {experiment_path}")

    dataset_path = (project_root / experiment["dataset"]).resolve()
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset config not found: {dataset_path}")
    dataset_raw = load_yaml_config(dataset_path)
    if "labels" not in dataset_raw:
        raise ValueError(f"Dataset config is missing labels: {dataset_path}")
    dataset = _prepare_dataset_config(dataset_raw, project_root)

    config = deepcopy(experiment)
    config["dataset"] = dataset
    config["project_root"] = str(project_root)
    config["paths"] = {
        "experiment_file": str(experiment_path),
        "dataset_file": str(dataset_path),
        "output_dir": _resolve_path(project_root, experiment["output_dir"]),
        "checkpoint_dir": _resolve_path(project_root, Path("checkpoint") / experiment["experiment"]["name"]),
        "visualization_dir": _resolve_path(project_root, Path("visualization") / experiment["experiment"]["name"]),
    }

    checkpoint = config["model"].get("checkpoint")
    config["model"]["checkpoint"] = _resolve_path(project_root, checkpoint)
    return config
