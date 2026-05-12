from __future__ import annotations

import csv
import json
import logging
import random
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from tqdm import tqdm

from utils.data import build_dataloader, inspect_dataset_config
from utils.visualize import render_validation_samples


class WandbLogger:
    """Optional W&B integration. A no-op when wandb is disabled or not installed."""

    def __init__(self, config: dict[str, Any], run_id: str) -> None:
        self._run = None
        wandb_cfg = (config.get("wandb") or {})
        if not wandb_cfg.get("enabled", False):
            return
        try:
            import wandb
        except ImportError:
            logging.getLogger(__name__).warning(
                "wandb not installed — run `pip install wandb` to enable W&B logging."
            )
            return
        self._run = wandb.init(
            project=wandb_cfg.get("project", "yolo26-multitask"),
            entity=wandb_cfg.get("entity") or None,
            name=wandb_cfg.get("run_name") or f"{config['experiment']['name']}_{run_id}",
            id=run_id,
            resume="allow",
            config={
                "experiment": config.get("experiment"),
                "runtime": config.get("runtime"),
                "model": config.get("model"),
                "training": config.get("training"),
                "losses": config.get("losses"),
            },
            tags=wandb_cfg.get("tags") or [],
        )

    @property
    def enabled(self) -> bool:
        return self._run is not None

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        if self._run is not None:
            self._run.log(metrics, step=step)

    def summary(self, key: str, value: Any) -> None:
        if self._run is not None:
            self._run.summary[key] = value

    def finish(self) -> None:
        if self._run is not None:
            self._run.finish()
            self._run = None


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TrainingHistoryLogger:
    HISTORY_FIELDS = [
        "run_id",
        "timestamp",
        "experiment_name",
        "phase",
        "phase_index",
        "phase_epoch",
        "phase_epochs",
        "global_epoch",
        "split",
        "device",
        "amp",
        "optimizer",
        "learning_rate",
        "image_height",
        "image_width",
        "batch_size",
        "num_workers",
        "freeze_backbone",
        "tasks",
        "batches",
        "samples",
        "epoch_seconds",
        "samples_per_second",
        "loss",
        "detection_loss",
        "drivable_area_loss",
        "lane_line_loss",
        "geometry_loss",
    ]

    def __init__(self, output_dir: Path, experiment_name: str, run_id: str, wandb_logger: WandbLogger | None = None) -> None:
        self.run_id = run_id
        self.experiment_name = experiment_name
        self.wandb = wandb_logger
        self.history_dir = output_dir / "history"
        self.history_dir.mkdir(parents=True, exist_ok=True)
        self.history_jsonl_path = self.history_dir / f"training_history_{run_id}.jsonl"
        self.history_csv_path = self.history_dir / f"training_history_{run_id}.csv"
        self.summary_path = self.history_dir / f"training_summary_{run_id}.json"
        self.log_path = self.history_dir / f"train_{run_id}.log"
        self.summary = {
            "run_id": run_id,
            "experiment_name": experiment_name,
            "started_at": _utc_timestamp(),
            "updated_at": _utc_timestamp(),
            "records_written": 0,
            "history_jsonl": str(self.history_jsonl_path),
            "history_csv": str(self.history_csv_path),
            "log_file": str(self.log_path),
            "latest": None,
            "latest_by_split": {},
            "best_by_split": {},
            "best_by_phase": {},
        }
        self.logger = self._build_logger()
        self._initialize_csv()
        self._write_summary()

    def _build_logger(self) -> logging.Logger:
        logger = logging.getLogger(f"StrategyTrainer.{self.experiment_name}.{self.run_id}")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()

        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

        file_handler = logging.FileHandler(self.log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
        return logger

    def _initialize_csv(self) -> None:
        self.history_jsonl_path.write_text("", encoding="utf-8")
        with self.history_csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.HISTORY_FIELDS)
            writer.writeheader()

    def record_setup(self, *, config: dict[str, Any], dataset_report: dict[str, Any], dry_run: bool) -> None:
        self.summary["dry_run"] = dry_run
        self.summary["config_files"] = {
            "experiment": config["paths"]["experiment_file"],
            "dataset": config["paths"]["dataset_file"],
            "output_dir": config["paths"]["output_dir"],
        }
        self.summary["dataset_report"] = {
            "name": dataset_report.get("name"),
            "manifests": {
                split: {
                    "exists": split_report.get("exists", False),
                    "samples": split_report.get("samples", 0),
                    "task_coverage": split_report.get("task_coverage", {}),
                }
                for split, split_report in dataset_report.get("manifests", {}).items()
            },
        }
        self.summary["phases"] = [phase.get("name") for phase in config["training"].get("phases", [])]
        self.summary["updated_at"] = _utc_timestamp()
        self._write_summary()
        mode = "dry-run" if dry_run else "train"
        self.logger.info(
            "Run initialized | run_id=%s mode=%s experiment=%s output_dir=%s",
            self.run_id,
            mode,
            self.experiment_name,
            config["paths"]["output_dir"],
        )

    def log_run_start(self, *, device: str, amp_enabled: bool, seed: int) -> None:
        self.summary["runtime"] = {
            "device": device,
            "amp": amp_enabled,
            "seed": seed,
        }
        self.summary["updated_at"] = _utc_timestamp()
        self._write_summary()
        self.logger.info(
            "Training started | device=%s amp=%s seed=%s history_jsonl=%s",
            device,
            amp_enabled,
            seed,
            self.history_jsonl_path,
        )
        if self.wandb and self.wandb.enabled:
            self.wandb.log({"system/device": device, "system/amp": amp_enabled, "system/seed": seed})

    def log_phase_start(self, phase: dict[str, Any], phase_index: int, *, image_size: tuple[int, int]) -> None:
        tasks = ",".join(self._task_names(phase)) or "none"
        self.logger.info(
            "Phase started | index=%s phase=%s epochs=%s lr=%s image_size=%sx%s freeze_backbone=%s tasks=%s",
            phase_index,
            phase["name"],
            phase["epochs"],
            phase.get("learning_rate"),
            image_size[0],
            image_size[1],
            phase.get("freeze_backbone", False),
            tasks,
        )

    def log_metrics(self, record: dict[str, Any]) -> None:
        record = {key: record.get(key) for key in self.HISTORY_FIELDS}
        with self.history_jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        with self.history_csv_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.HISTORY_FIELDS)
            writer.writerow(record)

        self.summary["records_written"] = int(self.summary.get("records_written", 0)) + 1
        self.summary["latest"] = record
        self.summary.setdefault("latest_by_split", {})[record["split"]] = record
        self.summary.setdefault("best_by_split", {})
        current_best = self.summary["best_by_split"].get(record["split"])
        if current_best is None or float(record["loss"]) < float(current_best["loss"]):
            self.summary["best_by_split"][record["split"]] = record

        phase_best = self.summary.setdefault("best_by_phase", {}).setdefault(record["phase"], {})
        current_phase_best = phase_best.get(record["split"])
        if current_phase_best is None or float(record["loss"]) < float(current_phase_best["loss"]):
            phase_best[record["split"]] = record

        self.summary["updated_at"] = _utc_timestamp()
        self._write_summary()
        self.logger.info(
            "Metrics | phase=%s epoch=%s/%s split=%s loss=%.5f det=%.5f drive=%.5f lane=%.5f geo=%.5f samples_per_second=%.2f lr=%.6f",
            record["phase"],
            record["phase_epoch"],
            record["phase_epochs"],
            record["split"],
            float(record["loss"]),
            float(record["detection_loss"]),
            float(record["drivable_area_loss"]),
            float(record["lane_line_loss"]),
            float(record["geometry_loss"]),
            float(record["samples_per_second"]),
            float(record["learning_rate"]),
        )
        if self.wandb and self.wandb.enabled:
            split = record["split"]
            self.wandb.log(
                {
                    f"{split}/loss": float(record["loss"]),
                    f"{split}/detection_loss": float(record["detection_loss"]),
                    f"{split}/drivable_area_loss": float(record["drivable_area_loss"]),
                    f"{split}/lane_line_loss": float(record["lane_line_loss"]),
                    f"{split}/geometry_loss": float(record["geometry_loss"]),
                    f"{split}/samples_per_second": float(record["samples_per_second"]),
                    "train/learning_rate": float(record["learning_rate"]),
                    "epoch": int(record["global_epoch"]),
                    "phase": record["phase"],
                },
                step=int(record["global_epoch"]),
            )

    def log_checkpoint(self, *, phase_name: str, checkpoint_path: Path) -> None:
        self.logger.info("Checkpoint saved | phase=%s path=%s", phase_name, checkpoint_path)
        if self.wandb and self.wandb.enabled:
            self.wandb.summary(f"checkpoint/{phase_name}", str(checkpoint_path))

    def log_dry_run_complete(self, summary_path: Path) -> None:
        self.logger.info("Dry-run complete | summary=%s", summary_path)

    def _write_summary(self) -> None:
        with self.summary_path.open("w", encoding="utf-8") as handle:
            json.dump(self.summary, handle, indent=2)

    @staticmethod
    def _task_names(phase: dict[str, Any]) -> list[str]:
        return [task_name for task_name, enabled in phase.get("tasks", {}).items() if enabled]


class StrategyTrainer:
    def __init__(self, config: dict[str, Any], dry_run: bool = False) -> None:
        self.config = config
        self.dry_run = dry_run
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.project_root = Path(config["project_root"])
        self.output_dir = Path(config["paths"]["output_dir"])
        self.checkpoint_dir = Path(config["paths"]["checkpoint_dir"])
        self.visualization_dir = Path(config["paths"]["visualization_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.visualization_dir.mkdir(parents=True, exist_ok=True)
        self.wandb_logger = WandbLogger(config, self.run_id)
        self.history_logger = TrainingHistoryLogger(
            output_dir=self.output_dir,
            experiment_name=config["experiment"]["name"],
            run_id=self.run_id,
            wandb_logger=self.wandb_logger,
        )

    def run(self) -> None:
        dataset_report = inspect_dataset_config(self.config["dataset"], self.project_root)
        self._write_json(self.output_dir / "dataset_report.json", dataset_report)
        self.history_logger.record_setup(config=self.config, dataset_report=dataset_report, dry_run=self.dry_run)
        if self.dry_run:
            summary = {
                "experiment": self.config["experiment"],
                "dataset_report": dataset_report,
                "phases": self.config["training"]["phases"],
                "next_steps": [
                    "Download the public datasets declared in config/datasets/public_multitask.yaml.",
                    "Run src/prepare_public_data.py to generate unified manifests from those public sources.",
                    "Validate the generated manifests with src/validate_dataset.py.",
                    "Place the official YOLO26 checkpoint under weights/.",
                    "Wire the external YOLO26 adapter before full production training.",
                ],
            }
            dry_run_summary_path = self.output_dir / "dry_run_summary.json"
            self._write_json(dry_run_summary_path, summary)
            self.history_logger.log_dry_run_complete(dry_run_summary_path)
            return

        self._run_training(dataset_report)
        self.wandb_logger.finish()

    def _run_training(self, dataset_report: dict[str, Any]) -> None:
        self._ensure_required_manifests(dataset_report)

        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Torch is not installed. Install requirements.txt before training.") from exc

        from model.multitask_yolo26 import build_model
        from utils.losses import drivable_area_loss, geometry_loss, lane_line_loss

        self._seed_everything(torch, int(self.config["runtime"].get("seed", 42)))
        device = self._select_device(torch, self.config["runtime"].get("device", "cuda"))
        model = build_model(self.config).to(device)
        amp_enabled = bool(self.config["runtime"].get("amp", True)) and device.type == "cuda"
        self.history_logger.log_run_start(
            device=str(device),
            amp_enabled=amp_enabled,
            seed=int(self.config["runtime"].get("seed", 42)),
        )

        global_epoch = 0
        for phase_index, phase in enumerate(self.config["training"]["phases"], start=1):
            if not phase.get("enabled", True):
                continue
            self._set_backbone_freeze(model, bool(phase.get("freeze_backbone", False)))
            image_size = tuple(phase.get("image_size") or self.config["dataset"]["image"].get("default_size", [640, 640]))
            batch_size = int(self.config["training"]["batch_size"])
            num_workers = int(self.config["training"].get("num_workers", 0))
            seg_oversample_factor = float(self.config["training"].get("seg_oversample_factor", 1.0))
            self.history_logger.log_phase_start(phase, phase_index, image_size=image_size)
            train_loader = build_dataloader(
                self.config["dataset"],
                split="train",
                image_size=image_size,
                batch_size=batch_size,
                num_workers=num_workers,
                shuffle=True,
                seg_oversample_factor=seg_oversample_factor,
            )
            val_loader = build_dataloader(
                self.config["dataset"],
                split="val",
                image_size=image_size,
                batch_size=batch_size,
                num_workers=num_workers,
                shuffle=False,
            )
            optimizer = self._build_optimizer(torch, model, float(phase.get("learning_rate", self.config["training"]["learning_rate"])))
            scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

            for epoch_index in range(1, int(phase["epochs"]) + 1):
                global_epoch += 1
                train_metrics = self._run_epoch(
                    torch=torch,
                    model=model,
                    loader=train_loader,
                    optimizer=optimizer,
                    scaler=scaler,
                    device=device,
                    amp_enabled=amp_enabled,
                    phase=phase,
                    training=True,
                    drivable_area_loss=drivable_area_loss,
                    lane_line_loss=lane_line_loss,
                    geometry_loss=geometry_loss,
                )
                self._append_metrics(
                    phase=phase,
                    phase_index=phase_index,
                    epoch_index=epoch_index,
                    global_epoch=global_epoch,
                    split="train",
                    metrics=train_metrics,
                    optimizer=optimizer,
                    device=device,
                    amp_enabled=amp_enabled,
                    image_size=image_size,
                    batch_size=batch_size,
                    num_workers=num_workers,
                )

                if epoch_index % int(self.config["training"].get("validation_interval", 1)) == 0:
                    val_metrics = self._run_epoch(
                        torch=torch,
                        model=model,
                        loader=val_loader,
                        optimizer=optimizer,
                        scaler=scaler,
                        device=device,
                        amp_enabled=amp_enabled,
                        phase=phase,
                        training=False,
                        drivable_area_loss=drivable_area_loss,
                        lane_line_loss=lane_line_loss,
                        geometry_loss=geometry_loss,
                    )
                    self._append_metrics(
                        phase=phase,
                        phase_index=phase_index,
                        epoch_index=epoch_index,
                        global_epoch=global_epoch,
                        split="val",
                        metrics=val_metrics,
                        optimizer=optimizer,
                        device=device,
                        amp_enabled=amp_enabled,
                        image_size=image_size,
                        batch_size=batch_size,
                        num_workers=num_workers,
                    )

                    # --- inference visualization ---
                    viz_cfg = self.config.get("visualization") or {}
                    if viz_cfg.get("enabled", False):
                        viz_interval = int(viz_cfg.get("interval", 5))
                        if global_epoch % viz_interval == 0 or epoch_index == int(phase["epochs"]):
                            import numpy as np  # lazy import to keep startup fast
                            viz_split = viz_cfg.get("split", "train")
                            viz_loader = train_loader if viz_split == "train" else val_loader
                            render_validation_samples(
                                model=model,
                                loader=viz_loader,
                                device=device,
                                torch=torch,
                                np=np,
                                output_dir=self.visualization_dir,
                                global_epoch=global_epoch,
                                phase_name=phase["name"],
                                experiment_name=self.config["experiment"]["name"],
                                num_samples=int(viz_cfg.get("num_samples", 8)),
                                mask_only=bool(viz_cfg.get("mask_only", True)),
                                wandb_logger=self.wandb_logger,
                            )

            checkpoint_path = self.checkpoint_dir / f"{phase['name']}.pt"
            torch.save(
                {
                    "config": self.config,
                    "phase": phase["name"],
                    "model_state_dict": model.state_dict(),
                },
                checkpoint_path,
            )
            self.history_logger.log_checkpoint(phase_name=phase["name"], checkpoint_path=checkpoint_path)

    def _run_epoch(
        self,
        *,
        torch: Any,
        model: Any,
        loader: Any,
        optimizer: Any,
        scaler: Any,
        device: Any,
        amp_enabled: bool,
        phase: dict[str, Any],
        training: bool,
        drivable_area_loss: Any,
        lane_line_loss: Any,
        geometry_loss: Any,
    ) -> dict[str, float]:
        totals = {
            "loss": 0.0,
            "detection_loss": 0.0,
            "drivable_area_loss": 0.0,
            "lane_line_loss": 0.0,
            "geometry_loss": 0.0,
        }
        batch_count = 0
        sample_count = 0
        model.train(training)
        phase_start = perf_counter()
        log_interval = int(self.config["training"].get("log_interval", 50))
        split_label = "train" if training else "val"
        epoch_label = f"{phase['name']} {split_label}"

        pbar = tqdm(
            loader,
            desc=epoch_label,
            unit="batch",
            dynamic_ncols=True,
            leave=False,
        )
        for batch in pbar:
            batch_count += 1
            sample_count += int(batch["images"].shape[0])
            batch = self._move_batch_to_device(batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)

            autocast_context = torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled) if amp_enabled else nullcontext()
            with autocast_context:
                outputs = model(batch["images"])
                loss_breakdown = self._compute_losses(
                    model=model,
                    batch=batch,
                    outputs=outputs,
                    phase=phase,
                    drivable_area_loss=drivable_area_loss,
                    lane_line_loss=lane_line_loss,
                    geometry_loss=geometry_loss,
                )
                total_loss = sum(loss_breakdown.values())

            if training:
                if amp_enabled:
                    scaler.scale(total_loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    total_loss.backward()
                gradient_clip = float(self.config["training"].get("gradient_clip_norm", 0.0))
                if gradient_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                if amp_enabled:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

            batch_loss = float(total_loss.detach().cpu().item())
            totals["loss"] += batch_loss
            for key, value in loss_breakdown.items():
                totals[f"{key}_loss"] += float(value.detach().cpu().item())

            running_avg = totals["loss"] / batch_count
            pbar.set_postfix(loss=f"{running_avg:.4f}", batch=batch_count)

            if batch_count % log_interval == 0:
                self.history_logger.logger.info(
                    "Batch | phase=%s split=%s batch=%d loss=%.5f det=%.5f drive=%.5f lane=%.5f geo=%.5f",
                    phase["name"],
                    split_label,
                    batch_count,
                    running_avg,
                    totals["detection_loss"] / batch_count,
                    totals["drivable_area_loss"] / batch_count,
                    totals["lane_line_loss"] / batch_count,
                    totals["geometry_loss"] / batch_count,
                )
        pbar.close()

        duration = max(perf_counter() - phase_start, 1e-6)
        if batch_count == 0:
            return {
                **{key: 0.0 for key in (*totals.keys(), "samples_per_second", "epoch_seconds")},
                "batches": 0,
                "samples": 0,
            }

        metrics = {key: value / batch_count for key, value in totals.items()}
        metrics["batches"] = batch_count
        metrics["samples"] = sample_count
        metrics["epoch_seconds"] = duration
        metrics["samples_per_second"] = sample_count / duration
        return metrics

    def _compute_losses(
        self,
        *,
        model: Any,
        batch: dict[str, Any],
        outputs: dict[str, Any],
        phase: dict[str, Any],
        drivable_area_loss: Any,
        lane_line_loss: Any,
        geometry_loss: Any,
    ) -> dict[str, Any]:
        losses = {}
        weights = self.config["losses"]
        tasks = phase.get("tasks", {})

        if tasks.get("detection", False):
            losses["detection"] = float(weights.get("detection", 1.0)) * model.compute_detection_loss(batch, outputs)
        if tasks.get("drivable_area", False):
            losses["drivable_area"] = float(weights.get("drivable_area", 1.0)) * drivable_area_loss(
                outputs["drivable_area"],
                batch["drivable_mask"],
                batch["drivable_valid"],
            )
        if tasks.get("lane_lines", False):
            losses["lane_line"] = float(weights.get("lane_lines", 1.0)) * lane_line_loss(
                outputs["lane_lines"],
                batch["lane_mask"],
                batch["lane_valid"],
            )
        if tasks.get("geometry", False) and outputs.get("geometry") is not None:
            losses["geometry"] = float(weights.get("geometry", 1.0)) * geometry_loss(
                outputs["geometry"],
                batch["geometry"],
                batch["geometry_valid"],
            )
        if not losses:
            raise RuntimeError(f"Phase does not enable any tasks: {phase['name']}")
        return losses

    def _move_batch_to_device(self, batch: dict[str, Any], device: Any) -> dict[str, Any]:
        moved = {}
        for key, value in batch.items():
            if hasattr(value, "to"):
                moved[key] = value.to(device)
            else:
                moved[key] = value
        return moved

    def _build_optimizer(self, torch: Any, model: Any, learning_rate: float) -> Any:
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer_name = str(self.config["training"].get("optimizer", "adamw")).lower()
        weight_decay = float(self.config["training"].get("weight_decay", 0.0))
        if optimizer_name == "sgd":
            return torch.optim.SGD(parameters, lr=learning_rate, momentum=0.9, weight_decay=weight_decay)
        return torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay)

    def _select_device(self, torch: Any, requested: str) -> Any:
        if requested == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(requested)

    def _seed_everything(self, torch: Any, seed: int) -> None:
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _set_backbone_freeze(self, model: Any, freeze_backbone: bool) -> None:
        for parameter in model.backbone.parameters():
            parameter.requires_grad = not freeze_backbone

    def _ensure_required_manifests(self, dataset_report: dict[str, Any]) -> None:
        missing = []
        for split in ("train", "val"):
            if not dataset_report["manifests"][split]["exists"]:
                missing.append(split)
        if missing:
            splits = ", ".join(missing)
            raise FileNotFoundError(f"Missing required manifests for training: {splits}")

    def _append_metrics(
        self,
        *,
        phase: dict[str, Any],
        phase_index: int,
        epoch_index: int,
        global_epoch: int,
        split: str,
        metrics: dict[str, Any],
        optimizer: Any,
        device: Any,
        amp_enabled: bool,
        image_size: tuple[int, int],
        batch_size: int,
        num_workers: int,
    ) -> None:
        tasks = [task_name for task_name, enabled in phase.get("tasks", {}).items() if enabled]
        payload = {
            "run_id": self.run_id,
            "timestamp": _utc_timestamp(),
            "experiment_name": self.config["experiment"]["name"],
            "phase": phase["name"],
            "phase_index": phase_index,
            "phase_epoch": epoch_index,
            "phase_epochs": int(phase["epochs"]),
            "global_epoch": global_epoch,
            "split": split,
            "device": str(device),
            "amp": amp_enabled,
            "optimizer": str(self.config["training"].get("optimizer", "adamw")).lower(),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "image_height": int(image_size[0]),
            "image_width": int(image_size[1]),
            "batch_size": batch_size,
            "num_workers": num_workers,
            "freeze_backbone": bool(phase.get("freeze_backbone", False)),
            "tasks": ",".join(tasks),
            "batches": int(metrics.get("batches", 0)),
            "samples": int(metrics.get("samples", 0)),
            "epoch_seconds": float(metrics.get("epoch_seconds", 0.0)),
            "samples_per_second": float(metrics.get("samples_per_second", 0.0)),
            "loss": float(metrics.get("loss", 0.0)),
            "detection_loss": float(metrics.get("detection_loss", 0.0)),
            "drivable_area_loss": float(metrics.get("drivable_area_loss", 0.0)),
            "lane_line_loss": float(metrics.get("lane_line_loss", 0.0)),
            "geometry_loss": float(metrics.get("geometry_loss", 0.0)),
        }
        self.history_logger.log_metrics(payload)

    def _write_json(self, path: Path, payload: dict[str, Any]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
