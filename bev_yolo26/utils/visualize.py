"""Inference visualization utilities for the YOLO26 multi-task model.

Produces per-epoch grid images showing:
  - Left panel : original image
  - Centre panel : predicted drivable (green) + lane (yellow) mask overlay
  - Right panel : ground-truth drivable (green) + lane (yellow) mask overlay

Saved under  visualization/<experiment_name>/epoch_<global_epoch>/
             e.g. visualization/yolo26s_multitask_track1/epoch_016/val_sample_001.jpg

Optionally logged to W&B as wandb.Image objects.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


def _to_numpy_uint8(tensor: Any, np: Any) -> Any:
    """Convert a (C, H, W) float32 image tensor in [0,1] to uint8 HWC."""
    arr = tensor.detach().cpu().float().numpy()
    arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
    return arr.transpose(1, 2, 0)  # HWC


def _sigmoid(x: Any, torch: Any) -> Any:
    return torch.sigmoid(x)


def _mask_to_numpy(logits: Any, torch: Any, np: Any) -> Any:
    """Sigmoid + threshold a (1, H, W) logit tensor → uint8 (H, W) binary mask."""
    prob = _sigmoid(logits.detach().cpu().float(), torch).squeeze(0).numpy()
    return (prob > 0.5).astype(np.uint8) * 255


def _gt_to_numpy(mask_tensor: Any, np: Any) -> Any:
    """Convert a (1, H, W) float32 GT mask (0/1) → uint8 (H, W)."""
    return (mask_tensor.detach().cpu().float().squeeze(0).numpy() * 255).astype(np.uint8)


def _overlay_mask(
    image_u8: Any,
    mask_u8: Any,
    colour: tuple[int, int, int],
    alpha: float,
    np: Any,
) -> Any:
    """Blend a binary uint8 mask onto an HWC uint8 image with the given colour."""
    out = image_u8.astype(np.float32).copy()
    where = mask_u8 > 127
    for ch, val in enumerate(colour):
        out[:, :, ch] = np.where(
            where,
            out[:, :, ch] * (1.0 - alpha) + val * alpha,
            out[:, :, ch],
        )
    return out.clip(0, 255).astype(np.uint8)


def _make_panel(
    image_u8: Any,
    pred_drivable: Any,
    pred_lane: Any,
    gt_drivable: Any,
    gt_lane: Any,
    np: Any,
) -> Any:
    """
    Build a horizontal triptych:
      [original | predictions | ground-truth]
    """
    DRIVABLE_COLOUR = (0, 200, 0)    # green
    LANE_COLOUR = (255, 220, 0)       # yellow
    ALPHA_DRIVE = 0.45
    ALPHA_LANE = 0.55

    pred = image_u8.copy()
    if pred_drivable is not None:
        pred = _overlay_mask(pred, pred_drivable, DRIVABLE_COLOUR, ALPHA_DRIVE, np)
    if pred_lane is not None:
        pred = _overlay_mask(pred, pred_lane, LANE_COLOUR, ALPHA_LANE, np)

    gt = image_u8.copy()
    if gt_drivable is not None:
        gt = _overlay_mask(gt, gt_drivable, DRIVABLE_COLOUR, ALPHA_DRIVE, np)
    if gt_lane is not None:
        gt = _overlay_mask(gt, gt_lane, LANE_COLOUR, ALPHA_LANE, np)

    h = image_u8.shape[0]
    divider = np.full((h, 4, 3), 64, dtype=np.uint8)  # thin grey separator
    return np.concatenate([image_u8, divider, pred, divider, gt], axis=1)


def render_validation_samples(
    *,
    model: Any,
    loader: Any,
    device: Any,
    torch: Any,
    np: Any,
    output_dir: Path,
    global_epoch: int,
    phase_name: str,
    experiment_name: str,
    num_samples: int = 8,
    mask_only: bool = True,
    wandb_logger: Any = None,
) -> None:
    """
    Run inference on val/train images and save overlay images.

    Parameters
    ----------
    model : YOLO26MultiTaskModel
    loader : DataLoader (train or val split)
    device : torch.device
    torch, np : torch and numpy modules
    output_dir : base visualization directory (visualization/<experiment_name>/)
    global_epoch : used for directory naming
    phase_name : logged in filenames
    experiment_name : subdirectory name
    num_samples : how many images to visualise
    mask_only : if True, skip samples that have neither drivable nor lane GT masks
    wandb_logger : WandbLogger instance (optional)
    """
    epoch_dir = output_dir / f"epoch_{global_epoch:04d}"
    epoch_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    collected = 0
    saved_paths: list[Path] = []
    wandb_images: list[Any] = []

    with torch.no_grad():
        for batch in loader:
            if collected >= num_samples:
                break

            images = batch["images"].to(device)
            gt_drivable_batch = batch["drivable_mask"]   # (B, 1, H, W)
            gt_lane_batch = batch["lane_mask"]            # (B, 1, H, W)
            drivable_valid_batch = batch["drivable_valid"]  # (B,)
            lane_valid_batch = batch["lane_valid"]          # (B,)

            autocast_ctx = (
                torch.autocast(device_type=device.type, dtype=torch.float16)
                if device.type == "cuda"
                else _nullcontext()
            )
            with autocast_ctx:
                outputs = model(images)

            pred_drivable_batch = outputs.get("drivable_area")   # (B, 1, H, W) logits
            pred_lane_batch = outputs.get("lane_lines")           # (B, 1, H, W) logits

            for i in range(images.shape[0]):
                if collected >= num_samples:
                    break

                has_drv_gt = bool(drivable_valid_batch[i].item() > 0.5)
                has_lane_gt = bool(lane_valid_batch[i].item() > 0.5)

                if mask_only and not has_drv_gt and not has_lane_gt:
                    continue  # skip samples with no GT masks

                collected += 1
                sample_idx = collected

                image_u8 = _to_numpy_uint8(images[i], np)

                pred_drv = (
                    _mask_to_numpy(pred_drivable_batch[i], torch, np)
                    if pred_drivable_batch is not None else None
                )
                pred_ln = (
                    _mask_to_numpy(pred_lane_batch[i], torch, np)
                    if pred_lane_batch is not None else None
                )
                gt_drv = _gt_to_numpy(gt_drivable_batch[i], np) if has_drv_gt else None
                gt_ln = _gt_to_numpy(gt_lane_batch[i], np) if has_lane_gt else None

                panel = _make_panel(image_u8, pred_drv, pred_ln, gt_drv, gt_ln, np)

                fname = f"{phase_name}_epoch{global_epoch:04d}_sample{sample_idx:03d}.jpg"
                out_path = epoch_dir / fname
                _save_image(panel, out_path)
                saved_paths.append(out_path)

                if wandb_logger is not None and wandb_logger.enabled:
                    try:
                        import wandb
                        gt_tags = "+".join(
                            t for t, flag in [("drv", has_drv_gt), ("lane", has_lane_gt)] if flag
                        ) or "no-gt"
                        caption = (
                            f"epoch {global_epoch} | {phase_name} | sample {sample_idx} | "
                            f"gt={gt_tags} | left=original  centre=pred  right=gt"
                        )
                        wandb_images.append(wandb.Image(panel, caption=caption))
                    except Exception:
                        pass

    if wandb_logger is not None and wandb_logger.enabled and wandb_images:
        try:
            wandb_logger.log(
                {"val/visualizations": wandb_images},
                step=global_epoch,
            )
        except Exception as exc:
            logger.warning("W&B image logging failed: %s", exc)

    logger.info(
        "Visualization saved | epoch=%d phase=%s samples=%d dir=%s",
        global_epoch,
        phase_name,
        len(saved_paths),
        epoch_dir,
    )


def _save_image(array: Any, path: Path) -> None:
    try:
        from PIL import Image as PILImage
        PILImage.fromarray(array).save(str(path), quality=92)
    except Exception as exc:
        logger.warning("Failed to save visualization %s: %s", path, exc)


class _nullcontext:
    """Minimal fallback context manager for Python < 3.10 or CPU paths."""
    def __enter__(self) -> _nullcontext:
        return self

    def __exit__(self, *_: Any) -> None:
        pass
