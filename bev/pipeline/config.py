"""Pipeline configuration dataclass.

All tuneable parameters live here so callers only need to import one
object rather than scattering keyword arguments across modules.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class PipelineConfig:
    # ── Detection model ───────────────────────────────────────────────
    weights: str = "../previous/Source Code - Demo/data/weights/yolopv2.pt"
    """Path to the YOLOPv2 TorchScript weight file."""

    img_size: int = 640
    """Square inference resolution (pixels, multiple of 32)."""

    conf_thres: float = 0.3
    """Minimum object-confidence score after NMS."""

    iou_thres: float = 0.45
    """IoU threshold for NMS."""

    classes: Optional[List[int]] = None
    """Filter detections to these class indices (None = all classes)."""

    agnostic_nms: bool = False
    """Class-agnostic NMS (merge boxes regardless of class)."""

    device: str = "cpu"
    """Torch device string: ``'cpu'``, ``'0'``, ``'0,1'``, etc."""

    # ── Input / output ────────────────────────────────────────────────
    source: str = "test/example6.png"
    """Path to an image, video, directory, or glob pattern."""

    nosave: bool = False
    """Skip writing output files when True."""

    # ── BEV canvas ────────────────────────────────────────────────────
    canvas_width: int = 640
    """Width of the bird's-eye-view canvas in pixels."""

    canvas_height: int = 480
    """Height of the bird's-eye-view canvas in pixels."""

    # ── Speed estimation ────────────────────────────────────────────
    road_width_m: float = 7.0
    """Assumed total road width in metres used by the metric calibration.
    Two-lane road: 2 × 3.5 m = 7.0.  Motorway (3 lanes): ~10.5 m."""

    no_speed: bool = False
    """Disable the speed estimation overlay when True."""

    save_tracks: bool = False
    """Write per-frame track states (position + velocity) to a
    ``<output>.tracks.jsonl`` file alongside the video output.
    Each line is a JSON object: ``{"frame": N, "tracks": [...]}``
    where each track has ``track_id``, ``bev_x``, ``bev_y``,
    ``x_m``, ``y_m``, ``vx_mps``, ``vy_mps``, ``speed_kmh``."""

    no_nearmiss: bool = False
    """Disable near-miss prediction when True."""

    nearmiss_samples: int = 30
    """Number of Monte Carlo samples per object per frame for the
    stochastic near-miss predictor.  Higher values improve PoNM accuracy
    at linear CPU cost; 30 samples < 1 ms/track on a modern CPU core."""

    # ── Model backend ─────────────────────────────────────────────────
    model_type: str = "yolopv2"
    """Which detector backend to use.
    ``'yolopv2'`` — original multi-task TorchScript model (default).
    ``'yolo26'``  — Ultralytics YOLO26 ``.pt`` weights trained for BEV."""

    yolo26_da_class: int = 0
    """Class index in the YOLO26 segmentation head that represents the
    drivable area (road surface).  Ignored when ``model_type='yolopv2'``."""

    yolo26_ll_class: int = 1
    """Class index in the YOLO26 segmentation head that represents lane
    lines.  Ignored when ``model_type='yolopv2'``."""
