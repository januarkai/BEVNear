from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _resolve_record_path(project_root: Path, manifest_dir: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    project_path = project_root / path
    if project_path.exists():
        return project_path
    return manifest_dir / path


def inspect_manifest(manifest_path: Path | None, sample_limit: int = 32) -> dict[str, Any]:
    if manifest_path is None:
        return {"exists": False, "path": None, "samples": 0, "preview": []}
    manifest_path = Path(manifest_path)
    report: dict[str, Any] = {
        "exists": manifest_path.exists(),
        "path": str(manifest_path),
        "samples": 0,
        "preview": [],
        "task_coverage": {
            "detections": 0,
            "drivable_mask": 0,
            "lane_mask": 0,
            "geometry": 0,
        },
    }
    if not manifest_path.exists():
        return report

    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            report["samples"] += 1
            if len(report["preview"]) >= sample_limit:
                continue
            sample = json.loads(line)
            report["preview"].append(
                {
                    "line": line_number,
                    "image": sample.get("image"),
                    "has_detections": bool(sample.get("detections")),
                    "has_drivable_mask": bool(sample.get("drivable_mask")),
                    "has_lane_mask": bool(sample.get("lane_mask")),
                    "has_geometry": bool(sample.get("geometry")),
                }
            )
            if sample.get("detections"):
                report["task_coverage"]["detections"] += 1
            if sample.get("drivable_mask"):
                report["task_coverage"]["drivable_mask"] += 1
            if sample.get("lane_mask"):
                report["task_coverage"]["lane_mask"] += 1
            if sample.get("geometry"):
                report["task_coverage"]["geometry"] += 1
    return report


def inspect_dataset_config(dataset_config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    manifests = {}
    for split in ("train", "val", "test"):
        manifest_value = dataset_config.get(f"{split}_manifest")
        manifest_path = Path(manifest_value) if manifest_value else None
        manifests[split] = inspect_manifest(manifest_path)

    public_sources = {}
    for source_name, source_config in (dataset_config.get("public_sources") or {}).items():
        root_value = source_config.get("root")
        root_path = project_root / Path(root_value) if root_value else None
        public_sources[source_name] = {
            "enabled": bool(source_config.get("enabled", False)),
            "root": str(root_path.resolve()) if root_path else None,
            "root_exists": bool(root_path and root_path.exists()),
        }
    return {
        "name": dataset_config.get("name"),
        "description": dataset_config.get("description"),
        "project_root": str(project_root),
        "manifests": manifests,
        "labels": dataset_config.get("labels", {}),
        "geometry": dataset_config.get("geometry", {}),
        "public_sources": public_sources,
    }


class MultiTaskDataset:
    def __init__(
        self,
        manifest_path: Path,
        project_root: Path,
        image_size: tuple[int, int],
        drivable_class_id: int | None = None,
        lane_class_id: int | None = None,
    ) -> None:
        import numpy as np
        import torch
        from PIL import Image

        self.np = np
        self.torch = torch
        self.Image = Image
        self.manifest_path = manifest_path
        self.project_root = project_root
        self.manifest_dir = manifest_path.parent
        self.image_size = image_size
        self.drivable_class_id = drivable_class_id
        self.lane_class_id = lane_class_id
        self.records = self._load_records(manifest_path)

    def _load_records(self, manifest_path: Path) -> list[dict[str, Any]]:
        records = []
        with manifest_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    def get_seg_weights(self, factor: float = 10.0) -> list[float]:
        """Per-sample weights for WeightedRandomSampler.

        Images that have at least one segmentation mask (drivable or lane) are
        assigned weight `factor`; images with no mask get weight 1.0.  This
        boosts mask-containing samples into almost every batch even when they
        represent only a small fraction of the dataset.
        """
        weights: list[float] = []
        for record in self.records:
            has_mask = bool(record.get("drivable_mask")) or bool(record.get("lane_mask"))
            weights.append(float(factor) if has_mask else 1.0)
        return weights

    def __len__(self) -> int:
        return len(self.records)

    def _load_image(self, value: str) -> Any:
        image_path = _resolve_record_path(self.project_root, self.manifest_dir, value)
        if image_path is None or not image_path.exists():
            raise FileNotFoundError(f"Image not found: {value}")
        image = self.Image.open(image_path).convert("RGB")
        height, width = self.image_size
        image = image.resize((width, height), resample=self.Image.BILINEAR)
        image_array = self.np.asarray(image, dtype=self.np.float32) / 255.0
        image_tensor = self.torch.from_numpy(image_array).permute(2, 0, 1)
        return image_tensor, str(image_path)

    def _load_mask(self, value: str | None, *, class_id: int | None = None) -> tuple[Any, Any]:
        height, width = self.image_size
        if not value:
            mask = self.torch.zeros((1, height, width), dtype=self.torch.float32)
            return mask, self.torch.tensor(0.0, dtype=self.torch.float32)
        mask_path = _resolve_record_path(self.project_root, self.manifest_dir, value)
        if mask_path is None or not mask_path.exists():
            mask = self.torch.zeros((1, height, width), dtype=self.torch.float32)
            return mask, self.torch.tensor(0.0, dtype=self.torch.float32)
        mask = self.Image.open(mask_path).convert("L")
        mask = mask.resize((width, height), resample=self.Image.NEAREST)
        raw = self.np.asarray(mask, dtype=self.np.float32)
        if class_id is not None:
            # Class-index encoded mask (e.g. BDD100K _train_id.png): extract the target class
            binary = (raw == float(class_id)).astype(self.np.float32)
        else:
            # Binary mask with positive pixels encoded as values > 127
            binary = (raw > 127.0).astype(self.np.float32)
        mask_tensor = self.torch.from_numpy(binary).unsqueeze(0)
        return mask_tensor, self.torch.tensor(1.0, dtype=self.torch.float32)

    def _load_geometry(self, geometry: dict[str, Any] | None) -> tuple[Any, Any]:
        if not geometry:
            vector = self.torch.zeros(4, dtype=self.torch.float32)
            return vector, self.torch.tensor(0.0, dtype=self.torch.float32)
        horizon = geometry.get("horizon_line")
        vertical_vp = geometry.get("vertical_vp")
        if not horizon or not vertical_vp:
            vector = self.torch.zeros(4, dtype=self.torch.float32)
            return vector, self.torch.tensor(0.0, dtype=self.torch.float32)
        vector = self.torch.tensor(
            [float(horizon[0]), float(horizon[1]), float(vertical_vp[0]), float(vertical_vp[1])],
            dtype=self.torch.float32,
        )
        return vector, self.torch.tensor(1.0, dtype=self.torch.float32)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        image_tensor, image_path = self._load_image(record["image"])
        drivable_mask, drivable_valid = self._load_mask(record.get("drivable_mask"), class_id=self.drivable_class_id)
        lane_mask, lane_valid = self._load_mask(record.get("lane_mask"), class_id=self.lane_class_id)
        geometry, geometry_valid = self._load_geometry(record.get("geometry"))
        return {
            "images": image_tensor,
            "detections": record.get("detections", []),
            "drivable_mask": drivable_mask,
            "drivable_valid": drivable_valid,
            "lane_mask": lane_mask,
            "lane_valid": lane_valid,
            "geometry": geometry,
            "geometry_valid": geometry_valid,
            "meta": {
                "image_path": image_path,
            },
        }


def collate_multitask_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    return {
        "images": torch.stack([item["images"] for item in batch]),
        "detections": [item["detections"] for item in batch],
        "drivable_mask": torch.stack([item["drivable_mask"] for item in batch]),
        "drivable_valid": torch.stack([item["drivable_valid"] for item in batch]),
        "lane_mask": torch.stack([item["lane_mask"] for item in batch]),
        "lane_valid": torch.stack([item["lane_valid"] for item in batch]),
        "geometry": torch.stack([item["geometry"] for item in batch]),
        "geometry_valid": torch.stack([item["geometry_valid"] for item in batch]),
        "meta": [item["meta"] for item in batch],
    }


def build_dataloader(
    dataset_config: dict[str, Any],
    split: str,
    image_size: tuple[int, int],
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    seg_oversample_factor: float = 1.0,
):
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler

    manifest_value = dataset_config.get(f"{split}_manifest")
    if not manifest_value:
        raise FileNotFoundError(f"No manifest configured for split '{split}'")
    manifest_path = Path(manifest_value)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found for split '{split}': {manifest_path}")

    labels = dataset_config.get("labels", {})
    drivable_class_id = labels.get("drivable_area", {}).get("source_class_id")
    lane_class_id = labels.get("lane_lines", {}).get("source_class_id")
    dataset = MultiTaskDataset(
        manifest_path=manifest_path,
        project_root=Path(dataset_config["project_root"]),
        image_size=image_size,
        drivable_class_id=drivable_class_id,
        lane_class_id=lane_class_id,
    )

    sampler = None
    if seg_oversample_factor > 1.0 and split == "train":
        weights = dataset.get_seg_weights(factor=seg_oversample_factor)
        sampler = WeightedRandomSampler(
            weights=torch.tensor(weights, dtype=torch.float32),
            num_samples=len(dataset),
            replacement=True,
        )
        shuffle = False  # mutually exclusive with sampler

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_multitask_batch,
    )
