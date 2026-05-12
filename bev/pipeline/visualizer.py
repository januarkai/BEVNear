"""BEV canvas rendering: segmentation warp, vehicle markers, lane lines, stitch.

All functions are stateless transforms that operate on NumPy arrays so
they are easy to unit-test in isolation.
"""
from __future__ import annotations

import hashlib
import warnings
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from pipeline.output import TrackState


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

def track_color(track_id: int) -> Tuple[int, int, int]:
    """Return a stable BGR colour derived from a track ID."""
    h = hashlib.md5(str(track_id).encode()).hexdigest()[:6]
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


# ---------------------------------------------------------------------------
# Segmentation overlay
# ---------------------------------------------------------------------------

def build_seg_overlay(
    frame: np.ndarray,
    da_mask: np.ndarray,
    ll_mask: np.ndarray,
) -> np.ndarray:
    """Blend drivable-area (green) and lane-line (red) masks onto *frame*.

    Returns a copy of *frame* with the overlays applied; the original
    array is not modified.
    """
    out = frame.copy()
    overlay = np.zeros_like(frame)
    overlay[da_mask == 1] = (0, 255, 0)   # green — drivable area
    overlay[ll_mask == 1] = (0, 0, 255)   # red   — lane lines
    mask = overlay.sum(axis=2) > 0
    out[mask] = (out[mask] * 0.5 + overlay[mask] * 0.5).astype(np.uint8)
    return out


def build_da_vis(da_mask: np.ndarray) -> np.ndarray:
    """Return a 3-channel BGR image of the drivable-area mask (orange tint)."""
    h, w = da_mask.shape
    vis = np.zeros((h, w, 3), dtype=np.uint8)
    vis[da_mask == 1] = (0, 125, 255)  # BGR orange
    return vis


def build_ll_binary(ll_mask: np.ndarray) -> np.ndarray:
    """Convert lane-line mask to a uint8 binary image suitable for connectedComponents."""
    return (ll_mask * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Lane-line fitting & projection
# ---------------------------------------------------------------------------

def _fit_lanes(n_labels: int, labels: np.ndarray) -> List[List[Tuple[int, int, int]]]:
    """Fit a cubic polynomial to each connected lane component.

    Returns a list of lanes; each lane is a list of ``(x, y, label_id)``
    tuples sampled along the fitted curve.
    """
    lanes: List[List[Tuple[int, int, int]]] = []
    for i in range(1, n_labels):
        pts = np.column_stack(np.where(labels == i))
        if len(pts) < 6:
            continue
        x, y = pts[:, 1].astype(float), pts[:, 0].astype(float)

        # Fallback for near-vertical / poorly spread components where y=f(x)
        # is ill-conditioned. Build a stable polyline by y-binning medians.
        if np.unique(x).size < 4 or np.ptp(x) < 3:
            y_bins = np.linspace(float(y.min()), float(y.max()), num=10)
            lane_pts: List[Tuple[int, int, int]] = []
            for b0, b1 in zip(y_bins[:-1], y_bins[1:]):
                m = (y >= b0) & (y <= b1)
                if m.any():
                    lane_pts.append((int(np.median(x[m])), int(np.median(y[m])), i))
            if len(lane_pts) >= 2:
                lanes.append(lane_pts)
            continue

        # Improve conditioning by normalizing x before polyfit and adapting degree.
        deg = int(min(3, max(1, np.unique(x).size - 1)))
        x_mean = float(np.mean(x))
        x_std = float(np.std(x))
        x_scale = x_std if x_std > 1e-6 else 1.0
        x_norm = (x - x_mean) / x_scale

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", np.RankWarning)
                coeffs = np.polyfit(x_norm, y, deg)
        except Exception:
            # Robust fallback: y-binned medians preserve lane geometry
            y_bins = np.linspace(float(y.min()), float(y.max()), num=10)
            lane_pts = []
            for b0, b1 in zip(y_bins[:-1], y_bins[1:]):
                m = (y >= b0) & (y <= b1)
                if m.any():
                    lane_pts.append((int(np.median(x[m])), int(np.median(y[m])), i))
            if len(lane_pts) >= 2:
                lanes.append(lane_pts)
            continue

        x_arr = np.linspace(float(x.min()), float(x.max()), num=12, dtype=np.float32)
        x_arr_norm = (x_arr - x_mean) / x_scale
        y_arr = np.polyval(coeffs, x_arr_norm)
        y_arr = np.clip(y_arr, 0, labels.shape[0] - 1).astype(int)
        lanes.append([(int(xi), int(yi), i) for xi, yi in zip(x_arr.astype(int), y_arr)])
    return lanes


def _divide_lane(ll_binary: np.ndarray) -> List[List[Tuple[int, int, int]]]:
    """Morphological cleaning then connected-components + polynomial fit."""
    k = np.ones((5, 5), np.uint8)
    cleaned = cv2.dilate(cv2.erode(ll_binary, k, iterations=1), k, iterations=1)
    n_labels, labels = cv2.connectedComponents(cleaned)
    return _fit_lanes(n_labels, labels)


def project_lane_lines(ll_binary: np.ndarray, H: np.ndarray) -> List[np.ndarray]:
    """Fit polynomial lane curves in image space and warp them to BEV.

    Returns a list of ``(M, 1, 2)`` float32 arrays — one per lane —
    ready for ``cv2.polylines``.
    """
    lanes = _divide_lane(ll_binary)
    if not lanes:
        return []
    warped: List[np.ndarray] = []
    for lane in lanes:
        pts = np.array(lane, dtype=np.float32)[:, :2].reshape(-1, 1, 2)
        warped.append(cv2.perspectiveTransform(pts, H))
    return warped


# ---------------------------------------------------------------------------
# Vehicle projection
# ---------------------------------------------------------------------------

def project_vehicles(
    det: np.ndarray,
    H: np.ndarray,
    tracker,
) -> np.ndarray:
    """Track detections and project their centres into BEV space.

    Parameters
    ----------
    det:
        ``(N, 6)`` NumPy array — ``[x1, y1, x2, y2, conf, cls]`` in
        **original-frame** pixel coordinates.
    H:
        ``3 × 3`` BEV homography matrix.
    tracker:
        A :class:`~bev.pipeline.tracker.Sort` instance.

    Returns
    -------
    np.ndarray
        ``(M, 3)`` array of ``[bev_x, bev_y, track_id]``.  Returns an
        empty ``(0, 3)`` array when there are no active tracks.
    """
    if det is None or len(det) == 0:
        tracked = tracker.update(np.empty((0, 5)))
    else:
        tracked = tracker.update(det[:, :5])   # xyxy + conf

    if len(tracked) == 0:
        return np.empty((0, 3))

    cx = ((tracked[:, 0] + tracked[:, 2]) / 2).reshape(-1, 1)
    cy = ((tracked[:, 1] + tracked[:, 3]) / 2).reshape(-1, 1)
    ids = tracked[:, 4].reshape(-1, 1)

    centres = np.hstack([cx, cy]).reshape(-1, 1, 2).astype(np.float32)
    bev_pts = cv2.perspectiveTransform(centres, H).reshape(-1, 2)
    return np.hstack([bev_pts, ids])


# ---------------------------------------------------------------------------
# Speed colour mapping
# ---------------------------------------------------------------------------

def _speed_color(speed_kmh: float) -> Tuple[int, int, int]:
    """Map speed (km/h) to a BGR colour: green → yellow → red.

    Thresholds are tuned for urban traffic:
      0–40 km/h  → green  (safe)
      40–80 km/h → yellow (caution)
      80+ km/h   → red    (high speed)
    """
    t = min(max(speed_kmh / 80.0, 0.0), 1.0)   # normalise to [0, 1]
    if t < 0.5:
        # green → yellow
        r = int(255 * t * 2)
        g = 255
    else:
        # yellow → red
        r = 255
        g = int(255 * (1.0 - (t - 0.5) * 2))
    return (0, g, r)  # BGR


# ---------------------------------------------------------------------------
# BEV canvas render
# ---------------------------------------------------------------------------

def _draw_velocity_arrow(
    canvas: np.ndarray,
    x: int,
    y: int,
    vx_mps: float,
    vy_mps: float,
    color: Tuple[int, int, int],
    max_len_px: int = 60,
) -> None:
    """Draw an arrow from *(x, y)* in the direction of *(vx, vy)*.

    Arrow length scales linearly with speed, capped at *max_len_px*.
    In BEV canvas coordinates +y is downward, but forward motion
    (positive vy) points toward the top of the canvas, so vy is negated.
    """
    speed_mps = (vx_mps ** 2 + vy_mps ** 2) ** 0.5
    if speed_mps < 0.1:
        return
    # Scale: 10 m/s → 40 px, capped at max_len_px
    arrow_len = min(speed_mps * 4.0, max_len_px)
    nx = vx_mps / speed_mps
    ny = -vy_mps / speed_mps  # flip: forward (positive vy) = up in image
    tip_x = int(x + nx * arrow_len)
    tip_y = int(y + ny * arrow_len)
    cv2.arrowedLine(canvas, (x, y), (tip_x, tip_y), color, 2,
                    cv2.LINE_AA, tipLength=0.35)


def render_bev(
    da_vis: np.ndarray,
    H: np.ndarray,
    canvas_size: Tuple[int, int],
    vehicle_pts: np.ndarray,
    lane_pts: List[np.ndarray],
    scale_factor: float,
    speeds: Optional[dict] = None,
    track_states: Optional[Dict[int, TrackState]] = None,
) -> np.ndarray:
    """Compose the BEV canvas.

    Parameters
    ----------
    da_vis:
        Coloured drivable-area image (HWC uint8) to warp.
    H:
        ``3 × 3`` homography.
    canvas_size:
        ``(width, height)`` of the output canvas.
    vehicle_pts:
        ``(M, 3)`` array from :func:`project_vehicles`.
    lane_pts:
        List of warped lane-point arrays from :func:`project_lane_lines`.
    scale_factor:
        Controls marker / line sizes.
    speeds:
        Optional ``{track_id: speed_kmh}`` dict from
        :class:`~speed.estimator.SpeedEstimator`.  Used when
        *track_states* is not provided.
    track_states:
        Optional ``{track_id: TrackState}`` dict.  When provided, each
        marker gains a velocity arrow, a ground-plane position label
        ``(x_m, y_m)``, and a velocity components label
        ``vx / vy (m/s)``.

    Returns
    -------
    np.ndarray
        The BEV canvas (HWC uint8 BGR).
    """
    canvas = cv2.warpPerspective(da_vis, H, canvas_size)

    # Draw vehicle markers
    radius = max(5, min(25, int(scale_factor * 800)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    for pt in vehicle_pts:
        x, y, vid = int(pt[0]), int(pt[1]), int(pt[2])
        dot_color = track_color(vid)
        cv2.circle(canvas, (x, y), radius, dot_color, -1)

        # Resolve speed and state from whichever source is available
        state: Optional[TrackState] = (track_states or {}).get(vid)
        if state is not None:
            spd = state.speed_kmh
        elif speeds is not None and vid in speeds:
            spd = speeds[vid]
        else:
            spd = None

        if spd is not None:
            txt_color = _speed_color(spd)
            line1 = f"#{vid}  {spd:.0f} km/h"
        else:
            txt_color = dot_color
            line1 = f"#{vid}"

        lx = x - radius
        ly = max(y - radius - 4, 10)
        cv2.putText(canvas, line1, (lx, ly), font, 0.50, txt_color, 2, cv2.LINE_AA)

        if state is not None:
            # Position label
            pos_label = f"({state.x_m:+.1f}, {state.y_m:.1f}) m"
            cv2.putText(canvas, pos_label, (lx, ly + 16), font, 0.40,
                        (255, 0, 0), 2, cv2.LINE_AA)
            # Velocity components label
            vel_label = f"vx:{state.vx_mps:+.1f} vy:{state.vy_mps:+.1f} m/s"
            cv2.putText(canvas, vel_label, (lx, ly + 30), font, 0.38,
                        (255, 0, 0), 2, cv2.LINE_AA)
            # Velocity arrow
            _draw_velocity_arrow(canvas, x, y, state.vx_mps, state.vy_mps, txt_color)

            # ── Near-miss risk overlay ─────────────────────────────────
            nm = state.near_miss
            if nm is not None and nm.risk_level.value > 0:  # not SAFE
                ring_color = nm.risk_color_bgr
                ring_r = radius + 5
                cv2.circle(canvas, (x, y), ring_r, ring_color, 2, cv2.LINE_AA)
                # PoNM + conflict type label (below velocity line)
                risk_label = f"{nm.risk_label}  PoNM:{nm.ponm:.2f}"
                cv2.putText(canvas, risk_label, (lx, ly + 46), font, 0.40,
                            ring_color, 2, cv2.LINE_AA)
                if nm.ttc is not None:
                    ttc_label = f"TTC:{nm.ttc:.1f}s  {nm.conflict_type.value}"
                    cv2.putText(canvas, ttc_label, (lx, ly + 60), font, 0.38,
                                ring_color, 1, cv2.LINE_AA)

    # Draw lane lines
    thickness = max(3, min(25, int(scale_factor * 1000)))
    for lane in lane_pts:
        pts_int = lane.reshape(-1, 2).astype(int)
        for i in range(len(pts_int) - 1):
            cv2.line(canvas, tuple(pts_int[i]), tuple(pts_int[i + 1]), (0, 0, 255), thickness)

    return canvas


# ---------------------------------------------------------------------------
# Detection overlay on source frame
# ---------------------------------------------------------------------------

def draw_detections(frame: np.ndarray, det: np.ndarray) -> np.ndarray:
    """Draw bounding boxes from *det* onto *frame* (in-place).

    *det* is an ``(N, 6)`` array of ``[x1, y1, x2, y2, conf, cls]``.
    """
    for *xyxy, conf, cls in det.tolist():
        x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2, cv2.LINE_AA)
        label = f"{int(cls)} {conf:.2f}"
        cv2.putText(
            frame, label,
            (x1, max(y1 - 5, 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (225, 255, 255), 1, cv2.LINE_AA,
        )
    return frame


# ---------------------------------------------------------------------------
# Output stitch
# ---------------------------------------------------------------------------

def stitch(frame: np.ndarray, bev: np.ndarray) -> np.ndarray:
    """Horizontally concatenate *frame* and *bev*, matching heights."""
    h = frame.shape[0]
    bev_h = bev.shape[0]
    if bev_h != h:
        scale = h / bev_h
        new_w = int(bev.shape[1] * scale)
        bev = cv2.resize(bev, (new_w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.hconcat([frame, bev])
