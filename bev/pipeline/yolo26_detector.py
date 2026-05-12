"""YOLO26 multi-task detection wrapper for the BEV pipeline.

Loads the custom ``YOLO26MultiTaskModel`` checkpoints produced by the
``bev_yolo26/`` training scaffold and exposes the same calling convention
as :class:`~pipeline.detector.YOLOPv2Detector` so the rest of the pipeline
stays unchanged.

Checkpoint format
-----------------
Each ``.pt`` file saved by the scaffold stores three keys::

    {
        "config":           <full experiment config dict>,
        "phase":            <training phase name string>,
        "model_state_dict": <nn.Module state dict>,
    }

The config embedded in the checkpoint is used to reconstruct the model
architecture via ``build_model(config)``, so no external YAML is needed.

Available checkpoints (``bev_yolo26/checkpoint/yolo26s_multitask_track1/``)
---------------------------------------------------------------------------
- ``backbone_warm_start.pt``  — after 5-epoch warm-up
- ``detection_road_lane.pt``  — after 60-epoch main training phase
- ``domain_finetune.pt``      — after 20-epoch fine-tune
- ``joint_finetune.pt``       — after 10-epoch joint fine-tune  ← recommended
- ``speed_recovery.pt``       — after final 10-epoch speed recovery

Example usage
-------------
::

    python run.py \\
      --model-type yolo26 \\
      --weights ../bev_yolo26/checkpoint/yolo26s_multitask_track1/joint_finetune.pt \\
      --source video.mp4 --device 0
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class Yolo26Detector:
    """Custom YOLO26 multi-task model wrapper compatible with the BEV pipeline.

    Loads the checkpoint produced by the ``bev_yolo26/`` training scaffold.
    The model forward pass returns detection boxes, a drivable-area mask and a
    lane-line mask — matching the three outputs of ``YOLOPv2Detector``.

    Parameters
    ----------
    weights:
        Path to a ``.pt`` checkpoint saved by the bev_yolo26 scaffold.
    device:
        Torch device string: ``'cpu'`` or a GPU index (e.g. ``'0'``).
    img_size:
        Square inference resolution (pixels, multiple of 32). The input frame
        is resized to this before being passed to the model.
    conf_thres:
        Minimum confidence threshold for detections (after NMS).
    iou_thres:
        IoU threshold for NMS.
    """

    STRIDE: int = 32

    # The bev_yolo26 scaffold lives one directory above bev/.
    _SCAFFOLD_ROOT = Path(__file__).parent.parent.parent / "bev_yolo26"

    def __init__(
        self,
        weights: str,
        device: str = "cpu",
        img_size: int = 640,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        da_class: int = 0,   # kept for API compatibility, not used
        ll_class: int = 1,   # kept for API compatibility, not used
    ) -> None:
        self.img_size = img_size
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

        _device = torch.device(
            "cuda:0" if (device != "cpu" and torch.cuda.is_available()) else "cpu"
        )
        self.device = _device

        # ── Add the scaffold to sys.path so its modules are importable ─
        scaffold = str(self._SCAFFOLD_ROOT)
        if scaffold not in sys.path:
            sys.path.insert(0, scaffold)

        from model.multitask_yolo26 import build_model  # type: ignore[import]

        ckpt = torch.load(weights, map_location="cpu", weights_only=False)
        config = ckpt["config"]
        model = build_model(config)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        model.to(_device)
        self.model = model
        self._half = _device.type != "cpu"
        if self._half:
            self.model.half()

        # Warm-up
        with torch.no_grad():
            dummy = torch.zeros(1, 3, img_size, img_size, device=_device)
            if self._half:
                dummy = dummy.half()
            self.model(dummy)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    @torch.no_grad()
    def __call__(
        self,
        im0: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run one forward pass on the original BGR frame.

        Parameters
        ----------
        im0:
            Original BGR frame, shape ``(H, W, 3)`` uint8.

        Returns
        -------
        det_np:
            ``(N, 6)`` float32 array in original-frame pixel coordinates:
            ``[x1, y1, x2, y2, conf, cls]``.  Empty ``(0, 6)`` when nothing
            is detected.
        da_mask:
            ``(H, W)`` int32 binary mask — 1 = drivable area, 0 = other.
        ll_mask:
            ``(H, W)`` int32 binary mask — 1 = lane line, 0 = other.
        """
        orig_h, orig_w = im0.shape[:2]

        # ── Pre-process: BGR → RGB, resize, normalise ─────────────────
        rgb = cv2.cvtColor(im0, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.img_size, self.img_size))
        t = torch.from_numpy(resized).permute(2, 0, 1).float().div(255.0)
        t = t.unsqueeze(0).to(self.device)
        if self._half:
            t = t.half()

        # ── Forward pass ──────────────────────────────────────────────
        outputs = self.model(t)

        # ── Drivable-area mask ─────────────────────────────────────────
        da_logits = outputs["drivable_area"].float()        # (1, 1, H, W)
        da_prob   = torch.sigmoid(da_logits).squeeze()      # (H, W)
        da_small  = (da_prob > 0.5).cpu().numpy().astype(np.uint8)
        da_mask   = cv2.resize(da_small, (orig_w, orig_h),
                               interpolation=cv2.INTER_NEAREST).astype(np.int32)

        # ── Lane-line mask ────────────────────────────────────────────
        ll_logits = outputs["lane_lines"].float()           # (1, 1, H, W)
        ll_prob   = torch.sigmoid(ll_logits).squeeze()      # (H, W)
        ll_small  = (ll_prob > 0.5).cpu().numpy().astype(np.uint8)
        ll_mask   = cv2.resize(ll_small, (orig_w, orig_h),
                               interpolation=cv2.INTER_NEAREST).astype(np.int32)

        # ── Detections ────────────────────────────────────────────────
        # The YOLO11 backbone returns (pred_tensor, feature_dict) in eval mode.
        # pred_tensor shape: (batch, 4+nc, num_anchors) — xyxy pixel + class scores.
        raw_dets = outputs["detections"]
        pred_tensor: torch.Tensor | None = None
        if isinstance(raw_dets, (list, tuple)) and len(raw_dets) >= 1:
            if isinstance(raw_dets[0], torch.Tensor):
                pred_tensor = raw_dets[0].float()   # (1, 4+nc, N)
        elif isinstance(raw_dets, torch.Tensor):
            pred_tensor = raw_dets.float()

        det_np = np.empty((0, 6), dtype=np.float32)
        if pred_tensor is not None:
            det_np = self._nms(pred_tensor, orig_w, orig_h)

        return det_np, da_mask, ll_mask

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _nms(
        self,
        pred: torch.Tensor,
        orig_w: int,
        orig_h: int,
    ) -> np.ndarray:
        """Apply NMS to YOLO11 eval-mode output.

        Parameters
        ----------
        pred:
            ``(1, 4+nc, num_anchors)`` tensor — xyxy pixel coords + class scores.
        orig_w, orig_h:
            Original frame size for rescaling boxes.

        Returns
        -------
        ``(M, 6)`` float32 array: ``[x1, y1, x2, y2, conf, cls]`` in original
        frame pixel coordinates.  Empty ``(0, 6)`` when nothing survives.
        """
        import torchvision  # already a transitive dep of torch

        # (1, 4+nc, N) → (N, 4+nc)
        p = pred[0].T.cpu().float()          # (N, 4+nc)
        boxes_cxcywh = p[:, :4]              # (N, 4)  — cx, cy, w, h in img_size pixels
        class_scores = p[:, 4:]              # (N, nc)

        # Convert xywh → xyxy
        cx, cy, w, h = boxes_cxcywh[:, 0], boxes_cxcywh[:, 1], boxes_cxcywh[:, 2], boxes_cxcywh[:, 3]
        boxes_xyxy = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=1)

        conf, cls_idx = class_scores.max(dim=1)
        keep = conf >= self.conf_thres
        if not keep.any():
            return np.empty((0, 6), dtype=np.float32)

        boxes_f = boxes_xyxy[keep]
        conf_f  = conf[keep]
        cls_f   = cls_idx[keep]

        # Per-class NMS via offset trick
        offsets = cls_f.float() * (boxes_f.max() + 1)
        boxes_offset = boxes_f + offsets[:, None]
        nms_idx = torchvision.ops.nms(boxes_offset, conf_f, self.iou_thres)

        boxes_out = boxes_f[nms_idx].numpy()       # (M, 4)
        conf_out  = conf_f[nms_idx].numpy()[:, None]
        cls_out   = cls_f[nms_idx].float().numpy()[:, None]

        # Rescale from img_size space to original frame
        sx = orig_w / self.img_size
        sy = orig_h / self.img_size
        boxes_out[:, [0, 2]] *= sx
        boxes_out[:, [1, 3]] *= sy

        return np.concatenate([boxes_out, conf_out, cls_out], axis=1).astype(np.float32)
