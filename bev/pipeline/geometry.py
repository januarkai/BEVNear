"""Bird's-eye-view homography computation.

Replaces the original TensorFlow CNN-based horizon/VP estimator with a
pure NumPy + OpenCV approach:

1. Extract the four extreme boundary points of the drivable-area mask to
   define the road quadrilateral in image space.
2. Map that quadrilateral to a top-down rectangle on the BEV canvas using
   ``cv2.getPerspectiveTransform``.

This requires no trained model and no TensorFlow dependency.  The quality
of the homography depends on how well the drivable-area mask covers the
actual road region; it is best computed from the first frame where the
road is fully visible.
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


def compute_bev_homography(
    da_mask: np.ndarray,
    canvas_w: int,
    canvas_h: int,
) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """Derive a perspective homography from the drivable-area segmentation mask.

    Parameters
    ----------
    da_mask:
        ``H × W`` binary int array where ``1`` marks drivable pixels.
    canvas_w, canvas_h:
        Target BEV canvas dimensions in pixels.

    Returns
    -------
    H:
        ``3 × 3`` float64 homography matrix, or ``None`` if the mask is
        too sparse to estimate a reliable transform.
    scale_factor:
        Approximate ratio of BEV pixels to image pixels along the road
        width axis.  Used downstream to choose marker / line sizes.
    """
    ys, xs = np.where(da_mask > 0)
    if len(ys) < 200:
        return None, None

    # ── 1. Find the four extreme road-boundary points ──────────────────
    bottom_y = int(ys.max())
    # Bottom row band: bottom 10 % of the road region height
    bot_band = ys >= (ys.min() + (bottom_y - ys.min()) * 0.9)
    bl = np.array([xs[bot_band].min(), ys[bot_band].max()], dtype=np.float32)
    br = np.array([xs[bot_band].max(), ys[bot_band].max()], dtype=np.float32)

    # Top row band: top 15 % of the road region height
    top_y = int(ys.min())
    road_h = bottom_y - top_y
    top_band = ys <= top_y + road_h * 0.15
    if top_band.sum() < 4:
        # Fall back to the top 10-percentile row
        p10 = int(np.percentile(ys, 10))
        top_band = ys <= p10

    tl = np.array([xs[top_band].min(), ys[top_band].min()], dtype=np.float32)
    tr = np.array([xs[top_band].max(), ys[top_band].min()], dtype=np.float32)

    src = np.array([tl, tr, br, bl], dtype=np.float32)

    # ── 2. Destination rectangle on the BEV canvas ────────────────────
    margin_x = canvas_w * 0.2
    dst = np.array(
        [
            [margin_x,             0.0          ],
            [canvas_w - margin_x,  0.0          ],
            [canvas_w - margin_x,  float(canvas_h)],
            [margin_x,             float(canvas_h)],
        ],
        dtype=np.float32,
    )

    H = cv2.getPerspectiveTransform(src, dst)

    road_width_px = float(br[0] - bl[0])
    scale_factor = (canvas_w * 0.6) / max(road_width_px, 1.0)

    return H, scale_factor


def find_seg_roi(da_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the extreme boundary pixels of the road mask.

    Returns ``(min_y_px, max_y_px, min_x_px, max_x_px)`` as ``(row, col)``
    coordinate arrays, matching the format used in the original pipeline for
    camera matrix estimation fallback paths.
    """
    coords = np.column_stack(np.where(da_mask != 0))
    if coords.size == 0:
        h, w = da_mask.shape
        return (
            np.array([0, 0]),
            np.array([h - 1, 0]),
            np.array([0, 0]),
            np.array([0, w - 1]),
        )
    min_y = coords[coords[:, 0].argmin()]
    max_y = coords[coords[:, 0].argmax()]
    min_x = coords[coords[:, 1].argmin()]
    max_x = coords[coords[:, 1].argmax()]
    return min_y, max_y, min_x, max_x
