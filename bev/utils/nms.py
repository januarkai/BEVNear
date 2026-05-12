"""Non-maximum suppression and bounding-box coordinate helpers.

All functions are adapted from the original YOLOPv2 utilities but are
contained here as stateless, well-typed helpers with no global state.
"""
from __future__ import annotations

import time
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torchvision


# ---------------------------------------------------------------------------
# Coordinate conversion helpers
# ---------------------------------------------------------------------------

def xywh2xyxy(x: torch.Tensor) -> torch.Tensor:
    """Convert boxes from (cx, cy, w, h) to (x1, y1, x2, y2)."""
    y = x.clone()
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def xyxy2xywh(x: torch.Tensor) -> torch.Tensor:
    """Convert boxes from (x1, y1, x2, y2) to (cx, cy, w, h)."""
    y = x.clone()
    y[:, 0] = (x[:, 0] + x[:, 2]) / 2
    y[:, 1] = (x[:, 1] + x[:, 3]) / 2
    y[:, 2] = x[:, 2] - x[:, 0]
    y[:, 3] = x[:, 3] - x[:, 1]
    return y


def scale_coords(
    img1_shape: Tuple[int, int],
    coords: torch.Tensor,
    img0_shape: Tuple[int, ...],
) -> torch.Tensor:
    """Rescale xyxy coords from ``img1_shape`` (letterboxed) to ``img0_shape`` (original)."""
    gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
    pad_x = (img1_shape[1] - img0_shape[1] * gain) / 2
    pad_y = (img1_shape[0] - img0_shape[0] * gain) / 2

    coords[:, [0, 2]] -= pad_x
    coords[:, [1, 3]] -= pad_y
    coords[:, :4] /= gain
    return _clip_coords(coords, img0_shape)


def _clip_coords(boxes: torch.Tensor, img_shape: Tuple[int, ...]) -> torch.Tensor:
    boxes[:, 0].clamp_(0, img_shape[1])
    boxes[:, 1].clamp_(0, img_shape[0])
    boxes[:, 2].clamp_(0, img_shape[1])
    boxes[:, 3].clamp_(0, img_shape[0])
    return boxes


# ---------------------------------------------------------------------------
# IoU
# ---------------------------------------------------------------------------

def box_iou(box1: torch.Tensor, box2: torch.Tensor) -> torch.Tensor:
    """Compute pairwise IoU between two sets of xyxy boxes."""

    def _area(b: torch.Tensor) -> torch.Tensor:
        return (b[2] - b[0]) * (b[3] - b[1])

    area1 = _area(box1.T)
    area2 = _area(box2.T)
    inter = (
        (torch.min(box1[:, None, 2:], box2[:, 2:]) - torch.max(box1[:, None, :2], box2[:, :2]))
        .clamp(0)
        .prod(2)
    )
    return inter / (area1[:, None] + area2 - inter)


# ---------------------------------------------------------------------------
# Non-maximum suppression
# ---------------------------------------------------------------------------

def non_max_suppression(
    prediction: torch.Tensor,
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    classes: Optional[List[int]] = None,
    agnostic: bool = False,
    max_det: int = 300,
) -> List[torch.Tensor]:
    """Run NMS on a (batch, N, 85) prediction tensor.

    Returns a list of (M, 6) tensors — one per image in the batch —
    containing (x1, y1, x2, y2, conf, cls).
    """
    nc = prediction.shape[2] - 5
    xc = prediction[..., 4] > conf_thres

    max_wh = 4096
    max_nms = 30_000
    time_limit = 10.0

    t0 = time.time()
    output: List[torch.Tensor] = [torch.zeros((0, 6), device=prediction.device)] * prediction.shape[0]

    for xi, x in enumerate(prediction):
        x = x[xc[xi]]
        if not x.shape[0]:
            continue

        x[:, 5:] *= x[:, 4:5]
        box = xywh2xyxy(x[:, :4])

        conf, j = x[:, 5:].max(1, keepdim=True)
        x = torch.cat((box, conf, j.float()), 1)[conf.view(-1) > conf_thres]

        if classes is not None:
            x = x[(x[:, 5:6] == torch.tensor(classes, device=x.device)).any(1)]

        n = x.shape[0]
        if not n:
            continue
        if n > max_nms:
            x = x[x[:, 4].argsort(descending=True)[:max_nms]]

        c = x[:, 5:6] * (0 if agnostic else max_wh)
        boxes, scores = x[:, :4] + c, x[:, 4]
        keep = torchvision.ops.nms(boxes, scores, iou_thres)
        if keep.shape[0] > max_det:
            keep = keep[:max_det]
        output[xi] = x[keep]

        if time.time() - t0 > time_limit:
            break

    return output
