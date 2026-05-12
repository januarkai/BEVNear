"""Structured per-track output for the BEV pipeline.

:class:`TrackState` is a plain dataclass that bundles everything a
downstream algorithm needs for one tracked object at one frame:

- **BEV canvas position** ``(bev_x, bev_y)`` in pixels — useful for
  further image-space operations.
- **Metric ground-plane position** ``(x_m, y_m)`` in metres — lateral
  and forward distance from the camera, ready for planning / prediction.
- **Metric velocity** ``(vx_mps, vy_mps)`` in m/s — derived from the
  CA-Kalman filter in :mod:`speed.estimator`.
- **Scalar speed** ``speed_kmh`` for display and thresholding.

Usage example
-------------
Import and use programmatically::

    from pipeline.output import TrackState, build_track_states

    states: list[TrackState] = build_track_states(
        bev_vehicles, calibration, speed_estimator, frame=k
    )
    for s in states:
        print(s.track_id, s.x_m, s.y_m, s.vx_mps, s.vy_mps)

Or consume the JSON-lines file written with ``--save-tracks``::

    import json
    with open("result_video.tracks.jsonl") as f:
        for line in f:
            frame_data = json.loads(line)
            for t in frame_data["tracks"]:
                ...  # t["x_m"], t["vx_mps"], etc.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, List, Optional

import numpy as np

if TYPE_CHECKING:
    from speed.calibration import BevMetricCalibration
    from speed.estimator import SpeedEstimator


@dataclass
class TrackState:
    """State snapshot for one tracked object at one frame.

    Attributes
    ----------
    track_id:
        Unique integer assigned by the SORT tracker.  Persistent across
        frames as long as the track is alive.
    frame:
        Zero-based frame index within the current source file.
    bev_x, bev_y:
        Position on the BEV canvas in pixels.
    x_m:
        Lateral position in metres.  Positive = right of camera.
    y_m:
        Forward (depth) position in metres.  Positive = ahead of camera.
    vx_mps:
        Lateral velocity in m/s.  Positive = moving right.
    vy_mps:
        Forward velocity in m/s.  Positive = moving away from camera.
    speed_kmh:
        Scalar ground-plane speed in km/h  (= sqrt(vx²+vy²) × 3.6,
        EMA-smoothed).
    """

    track_id: int
    frame: int
    bev_x: float
    bev_y: float
    x_m: float
    y_m: float
    vx_mps: float
    vy_mps: float
    speed_kmh: float
    near_miss: Optional[Any] = field(default=None)
    """Optional NearMissResult for this track.  None when near-miss prediction
    is disabled.  Excluded from to_dict() as a raw object but its key fields
    are inlined into the JSON output."""

    def to_dict(self) -> dict:
        """Return a JSON-serialisable dict.

        The ``near_miss`` object field is not directly serialisable, so its
        key fields are inlined as top-level keys when present:
        ``risk_level``, ``ponm``, ``conflict``, ``ttc``, ``is_near_miss``.
        """
        d = {
            "track_id":  self.track_id,
            "frame":     self.frame,
            "bev_x":     self.bev_x,
            "bev_y":     self.bev_y,
            "x_m":       self.x_m,
            "y_m":       self.y_m,
            "vx_mps":    self.vx_mps,
            "vy_mps":    self.vy_mps,
            "speed_kmh": self.speed_kmh,
        }
        nm = self.near_miss
        if nm is not None:
            d["risk_level"]   = nm.risk_level.name
            d["ponm"]         = round(nm.ponm, 4)
            d["conflict"]     = nm.conflict_type.value
            d["ttc"]          = round(nm.ttc, 3) if nm.ttc is not None else None
            d["is_near_miss"] = nm.is_near_miss
        return d


def build_track_states(
    bev_vehicles: np.ndarray,
    calibration: "BevMetricCalibration",
    speed_estimator: Optional["SpeedEstimator"],
    frame: int = 0,
    near_miss_results: Optional[dict] = None,
) -> List[TrackState]:
    """Assemble :class:`TrackState` objects for every track in *bev_vehicles*.

    Parameters
    ----------
    bev_vehicles:
        ``(M, 3)`` float array of ``[bev_x_px, bev_y_px, track_id]`` as
        returned by :func:`~pipeline.visualizer.project_vehicles`.
        Pass an empty ``(0, 3)`` array when there are no detections.
    calibration:
        :class:`~speed.calibration.BevMetricCalibration` instance for
        the current video/canvas geometry.
    speed_estimator:
        :class:`~speed.estimator.SpeedEstimator` instance (already
        updated for this frame).  If ``None`` or a track has not yet
        converged, velocity fields default to ``0.0``.
    frame:
        Frame index to embed in each :class:`TrackState`.
    near_miss_results:
        Optional ``{track_id: NearMissResult}`` dict from
        :class:`~nearmiss.adapter.NearMissAdapter`.  When provided, each
        :class:`TrackState` carries the corresponding
        :class:`~nearmiss.adapter.NearMissResult` in its ``near_miss`` field.

    Returns
    -------
    list[TrackState]
        One entry per row in *bev_vehicles*, ordered the same way.
    """
    states: List[TrackState] = []

    for row in bev_vehicles:
        bev_x, bev_y, tid = float(row[0]), float(row[1]), int(row[2])
        x_m, y_m = calibration.px_to_m(bev_x, bev_y)

        vx_mps: float = 0.0
        vy_mps: float = 0.0
        speed_kmh: float = 0.0

        if speed_estimator is not None:
            vel = speed_estimator.get_velocity_mps(tid)
            if vel is not None:
                vx_mps = float(vel[0])
                vy_mps = float(vel[1])
            spd = speed_estimator.get_speed_kmh(tid)
            if spd is not None:
                speed_kmh = float(spd)

        states.append(TrackState(
            track_id=tid,
            frame=frame,
            bev_x=round(bev_x, 2),
            bev_y=round(bev_y, 2),
            x_m=round(x_m, 3),
            y_m=round(y_m, 3),
            vx_mps=round(vx_mps, 4),
            vy_mps=round(vy_mps, 4),
            speed_kmh=round(speed_kmh, 2),
            near_miss=(near_miss_results or {}).get(tid),
        ))

    return states
