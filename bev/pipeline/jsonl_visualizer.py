"""Simulator-style visualization for BEV JSONL track output.

This module renders a standalone dashboard from ``.tracks.jsonl`` produced by
``run.py --save-tracks``. The layout is intentionally separate from the normal
pipeline visualization and includes:

- left: BEV scene (road, lanes, ego vehicle, tracked objects)
- right: risk/conflict summary, ego properties, and per-object table
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Tuple

import cv2
import numpy as np


_RISK_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "SAFE": (0, 200, 0),
    "WARNING": (0, 210, 255),
    "NEAR_MISS": (0, 130, 255),
    "COLLISION": (0, 0, 255),
}


@dataclass
class EgoState:
    """Estimated ego properties from relative object motion."""

    vx_mps: float
    vy_mps: float
    speed_kmh: float


def nearest_track(tracks: List[Dict[str, Any]]) -> Dict[str, Any] | None:
    """Return the nearest track to ego (origin) using ground-plane distance."""
    if not tracks:
        return None

    def _dist(t: Dict[str, Any]) -> float:
        x_m = float(t.get("x_m", 0.0))
        y_m = float(t.get("y_m", 0.0))
        return float((x_m ** 2 + y_m ** 2) ** 0.5)

    return min(tracks, key=_dist)


def estimate_ego_state(tracks: List[Dict[str, Any]]) -> EgoState:
    """Estimate ego velocity from relative track velocities.

    The pipeline exports object motion in camera-relative metric coordinates.
    For road scenes with many static/background vehicles, ego forward speed is
    approximately the opposite of the median object forward velocity.
    """
    if not tracks:
        return EgoState(vx_mps=0.0, vy_mps=0.0, speed_kmh=0.0)

    vx_vals = [float(t.get("vx_mps", 0.0)) for t in tracks]
    vy_vals = [float(t.get("vy_mps", 0.0)) for t in tracks]

    ego_vx = -float(np.median(vx_vals)) if vx_vals else 0.0
    ego_vy = -float(np.median(vy_vals)) if vy_vals else 0.0
    ego_speed_kmh = float((ego_vx ** 2 + ego_vy ** 2) ** 0.5 * 3.6)
    return EgoState(vx_mps=ego_vx, vy_mps=ego_vy, speed_kmh=ego_speed_kmh)


def _m_to_canvas(
    x_m: float,
    y_m: float,
    scene_w: int,
    scene_h: int,
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
) -> Tuple[int, int, float, float, int, int, int, int]:
    left, right, top, bottom = 48, 48, 36, 90
    sx = (scene_w - left - right) / max(1e-6, (x_range[1] - x_range[0]))
    sy = (scene_h - top - bottom) / max(1e-6, (y_range[1] - y_range[0]))

    # Use anisotropic projection so long forward range doesn't squash X.
    cx = int(left + (x_m - x_range[0]) * sx)
    cy = int(scene_h - bottom - (y_m - y_range[0]) * sy)
    return cx, cy, sx, sy, left, top, right, bottom


def _draw_scene_background(
    canvas: np.ndarray,
    scene_w: int,
    scene_h: int,
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
    lane_width_m: float,
    lanes_total: int,
) -> None:
    road_half = lane_width_m * lanes_total / 2.0

    # Asphalt gradient-like slab
    for i in range(scene_h):
        shade = int(24 + 22 * (i / max(1, scene_h - 1)))
        cv2.line(canvas, (0, i), (scene_w - 1, i), (shade, shade, shade), 1)

    # Road area
    x0, y0, _, _, _, _, _, _ = _m_to_canvas(-road_half, y_range[0], scene_w, scene_h, x_range, y_range)
    x1, y1, _, _, _, _, _, _ = _m_to_canvas(road_half, y_range[1], scene_w, scene_h, x_range, y_range)
    cv2.rectangle(canvas, (min(x0, x1), min(y0, y1)), (max(x0, x1), max(y0, y1)), (42, 42, 42), -1)

    # Lane markings
    lane_count_each_side = max(1, lanes_total // 2)
    for i in range(-lane_count_each_side, lane_count_each_side + 1):
        x_lane = i * lane_width_m
        x, yb, _, _, _, _, _, _ = _m_to_canvas(x_lane, y_range[0], scene_w, scene_h, x_range, y_range)
        _, yt, _, _, _, _, _, _ = _m_to_canvas(x_lane, y_range[1], scene_w, scene_h, x_range, y_range)
        if i == 0:
            cv2.line(canvas, (x, yb), (x, yt), (0, 220, 255), 2, cv2.LINE_AA)
        else:
            cv2.line(canvas, (x, yb), (x, yt), (215, 215, 215), 1, cv2.LINE_AA)

    # Border frame
    cv2.rectangle(canvas, (0, 0), (scene_w - 1, scene_h - 1), (70, 70, 70), 1)


def render_dashboard_frame(
    frame_data: Dict[str, Any],
    width: int = 1400,
    height: int = 820,
    info_panel_width: int = 420,
    x_range: Tuple[float, float] | None = None,
    y_range: Tuple[float, float] | None = None,
    lane_width_m: float = 3.5,
    lanes_total: int = 4,
) -> np.ndarray:
    """Render one simulator-like dashboard frame from a JSONL record."""
    frame_idx = int(frame_data.get("frame", 0))
    tracks: List[Dict[str, Any]] = list(frame_data.get("tracks", []))

    if x_range is None or y_range is None:
        xs = [float(t.get("x_m", 0.0)) for t in tracks]
        ys = [float(t.get("y_m", 0.0)) for t in tracks]
        road_half = lane_width_m * lanes_total / 2.0

        if x_range is None:
            max_abs_x = max([abs(v) for v in xs], default=0.0)
            half = max(road_half + 1.5, max_abs_x + 2.5)
            x_range = (-half, half)
        if y_range is None:
            y_max = max(12.0, max(ys, default=0.0) + 6.0)
            y_range = (-2.0, y_max)

    scene_w = width - info_panel_width
    canvas = np.zeros((height, width, 3), dtype=np.uint8)

    scene = canvas[:, :scene_w]
    panel = canvas[:, scene_w:]

    _draw_scene_background(scene, scene_w, height, x_range, y_range, lane_width_m, lanes_total)

    # Ego vehicle at origin
    ego = estimate_ego_state(tracks)
    nearest = nearest_track(tracks)
    ex, ey, sx, sy, _, _, _, _ = _m_to_canvas(0.0, 0.0, scene_w, height, x_range, y_range)
    ego_w = int(max(10, 1.4 * sx))
    ego_l = int(max(16, 3.2 * sy))
    ego_poly = np.array([
        [ex - ego_w // 2, ey],
        [ex - ego_w // 2, ey - ego_l],
        [ex + ego_w // 2, ey - ego_l],
        [ex + ego_w // 2, ey],
    ], dtype=np.int32)
    cv2.fillConvexPoly(scene, ego_poly, (200, 80, 20))
    cv2.polylines(scene, [ego_poly], True, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(scene, "EGO", (ex - 18, ey + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 2, cv2.LINE_AA)

    risk_counter: Counter[str] = Counter()
    conflict_counter: Counter[str] = Counter()

    for t in tracks:
        x_m = float(t.get("x_m", 0.0))
        y_m = float(t.get("y_m", 0.0))
        vx = float(t.get("vx_mps", 0.0))
        vy = float(t.get("vy_mps", 0.0))
        tid = int(t.get("track_id", -1))

        risk = str(t.get("risk_level", "SAFE"))
        conflict = str(t.get("conflict", "none"))
        ponm = float(t.get("ponm", 0.0))

        risk_counter[risk] += 1
        if conflict != "none":
            conflict_counter[conflict] += 1

        cx, cy, sx, sy, _, _, _, _ = _m_to_canvas(x_m, y_m, scene_w, height, x_range, y_range)
        color = _RISK_COLORS_BGR.get(risk, (230, 230, 230))

        obj_w = int(max(8, 1.0 * sx))
        obj_l = int(max(12, 2.2 * sy))
        p0 = (cx - obj_w // 2, cy)
        p1 = (cx + obj_w // 2, cy - obj_l)
        cv2.rectangle(scene, p0, p1, (70, 70, 70), -1)
        cv2.rectangle(scene, p0, p1, color, 2)

        if risk in {"WARNING", "NEAR_MISS", "COLLISION"}:
            cv2.circle(scene, (cx, cy - obj_l // 2), obj_l // 2 + 6, color, 2, cv2.LINE_AA)

        vel_scale_x = max(12.0, sx * 0.9)
        vel_scale_y = max(12.0, sy * 3.2)
        tip = (int(cx + vx * vel_scale_x), int(cy - obj_l // 2 - vy * vel_scale_y))
        cv2.arrowedLine(scene, (cx, cy - obj_l // 2), tip, (255, 255, 0), 2, cv2.LINE_AA, tipLength=0.25)

        label = f"#{tid} {ponm:.2f}"
        cv2.putText(scene, label, (cx - 26, cy - obj_l - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 2, cv2.LINE_AA)

    # Right panel
    panel[:] = (22, 22, 22)
    cv2.rectangle(panel, (0, 0), (info_panel_width - 1, height - 1), (70, 70, 70), 1)

    def ptxt(text: str, y: int, color: tuple[int, int, int] = (230, 230, 230), scale: float = 0.54, thick: int = 1) -> int:
        cv2.putText(panel, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
        return y + int(28 * max(scale, 0.5))

    y = 36
    y = ptxt("SIM-STYLE JSONL VIEW", y, (255, 235, 140), 0.7, 2)
    y = ptxt(f"Frame: {frame_idx}", y)
    y += 8

    y = ptxt("Nearest Object", y, (170, 230, 255), 0.6, 2)
    if nearest is None:
        y = ptxt("none", y)
    else:
        ntid = int(nearest.get("track_id", -1))
        nrisk = str(nearest.get("risk_level", "SAFE"))
        nponm = float(nearest.get("ponm", 0.0))
        ncf = str(nearest.get("conflict", "none"))
        nttc = nearest.get("ttc", None)
        nx = float(nearest.get("x_m", 0.0))
        ny = float(nearest.get("y_m", 0.0))
        nvx = float(nearest.get("vx_mps", 0.0))
        nvy = float(nearest.get("vy_mps", 0.0))
        nspd = float(nearest.get("speed_kmh", 0.0))
        nd = float((nx ** 2 + ny ** 2) ** 0.5)
        y = ptxt(f"id: #{ntid}", y, _RISK_COLORS_BGR.get(nrisk, (220, 220, 220)))
        y = ptxt(f"dist: {nd:.2f} m", y)
        y = ptxt(f"x,y: ({nx:+.2f}, {ny:.2f})", y)
        y = ptxt(f"vx,vy: ({nvx:+.2f}, {nvy:+.2f})", y)
        y = ptxt(f"speed: {nspd:.2f} km/h", y)
        y = ptxt(f"risk: {nrisk}  p:{nponm:.2f}", y, _RISK_COLORS_BGR.get(nrisk, (220, 220, 220)))
        ttc_txt = "-" if nttc is None else f"{float(nttc):.2f}s"
        y = ptxt(f"cf:{ncf}  ttc:{ttc_txt}", y)

    # Keep estimated ego speed as compact secondary telemetry.
    y += 2
    y = ptxt("Estimated Ego Speed", y, (130, 180, 220), 0.5, 1)
    y = ptxt(f"{ego.speed_kmh:.2f} km/h", y, (130, 180, 220), 0.5, 1)
    y += 8

    y = ptxt("Risk Summary", y, (170, 230, 255), 0.6, 2)
    y = ptxt(f"tracks: {len(tracks)}", y)
    for key in ("COLLISION", "NEAR_MISS", "WARNING", "SAFE"):
        val = risk_counter.get(key, 0)
        y = ptxt(f"{key:>9}: {val}", y, _RISK_COLORS_BGR.get(key, (220, 220, 220)))

    if conflict_counter:
        y += 6
        y = ptxt("Conflicts", y, (170, 230, 255), 0.6, 2)
        for name, cnt in conflict_counter.most_common(5):
            y = ptxt(f"{name}: {cnt}", y)

    y += 8
    y = ptxt("Tracked Objects", y, (170, 230, 255), 0.6, 2)

    ranked = sorted(
        tracks,
        key=lambda t: (
            float(t.get("ponm", 0.0)),
            float(t.get("speed_kmh", 0.0)),
        ),
        reverse=True,
    )

    for t in ranked[:8]:
        tid = int(t.get("track_id", -1))
        r = str(t.get("risk_level", "SAFE"))
        ponm = float(t.get("ponm", 0.0))
        ctype = str(t.get("conflict", "none"))
        ttc = t.get("ttc", None)
        speed = float(t.get("speed_kmh", 0.0))
        y = ptxt(f"#{tid} {r} p={ponm:.2f} v={speed:.1f}", y, _RISK_COLORS_BGR.get(r, (220, 220, 220)), 0.48)
        ttc_txt = "-" if ttc is None else f"{float(ttc):.2f}s"
        y = ptxt(f"   cf:{ctype} ttc:{ttc_txt}", y, (180, 180, 180), 0.45)

    return canvas
