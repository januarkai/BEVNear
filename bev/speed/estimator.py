"""Per-track speed estimator orchestrator.

Architecture
------------
For each active SORT track the estimator maintains an independent
:class:`~speed.kalman_ca.CAKalmanFilter` in metric ground-plane
coordinates.  Each frame:

1. Convert the BEV pixel position to metres via
   :class:`~speed.calibration.BevMetricCalibration`.
2. Run *predict* then *update* on the per-track filter.
3. Extract the filtered velocity vector and convert to km/h.
4. Apply Exponential Moving Average (EMA) to suppress momentary spikes
   from track-association noise.
5. Return a ``{track_id: speed_kmh}`` mapping ready for the visualiser.

Track lifecycle
---------------
- A filter is created on the first frame a track ID appears.
- If a track ID disappears for more than ``max_age`` consecutive frames
  (passed through from SORT) its filter is removed.  Here we use a
  simpler staleness counter: any track missing from the current frame's
  BEV points is aged.  After ``_STALE_TTL`` misses the filter is purged.

EMA smoothing
-------------
The raw Kalman speed tends to show brief spikes (≈ 1–2 frames) when a
track is re-associated after an occlusion.  A low-pass EMA with
α = 0.35 suppresses these without introducing visible lag at 25–30 fps:

    speed_ema[t] = α · speed_raw[t] + (1 − α) · speed_ema[t−1]

The EMA window effective length is approximately 1 / (1 − α) ≈ 3 frames,
which is short enough to follow genuine acceleration events.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from speed.calibration import BevMetricCalibration
from speed.kalman_ca import CAKalmanFilter


# Maximum frames a track can be absent before its filter is deleted
_STALE_TTL: int = 5


class SpeedEstimator:
    """Online per-track speed estimator using CA-Kalman + EMA.

    Parameters
    ----------
    calibration:
        :class:`~speed.calibration.BevMetricCalibration` instance that
        converts BEV canvas pixels to ground-plane metres.
    fps:
        Video frame rate.  Must be > 0.  Determines the Kalman dt.
    sigma_a:
        Acceleration process noise (m/s²).  Higher values make the filter
        more responsive to sudden manoeuvres at the cost of noisier speed
        readouts.  Recommended: 1.5–3.0 for urban driving.
    sigma_obs:
        BEV position observation noise (metres).  Accounts for homography
        reprojection error and tracker jitter.  Recommended: 1.0–2.0 m.
    ema_alpha:
        EMA smoothing factor ∈ (0, 1].  Closer to 1 → less smoothing;
        closer to 0 → more smoothing.  Default 0.35 gives ~3-frame lag.
    """

    def __init__(
        self,
        calibration: BevMetricCalibration,
        fps: float = 30.0,
        sigma_a: float = 2.0,
        sigma_obs: float = 1.5,
        ema_alpha: float = 0.35,
    ) -> None:
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        self._cal = calibration
        self._dt: float = 1.0 / fps
        self._sigma_a = sigma_a
        self._sigma_obs = sigma_obs
        self._alpha = ema_alpha

        # Per-track state
        self._filters: Dict[int, CAKalmanFilter] = {}
        self._ema_speed: Dict[int, float] = {}   # km/h, EMA-smoothed
        self._stale: Dict[int, int] = {}          # frames-absent counter

    # ------------------------------------------------------------------
    # Primary interface
    # ------------------------------------------------------------------

    def update(self, bev_pts: np.ndarray) -> Dict[int, float]:
        """Process one frame of BEV vehicle positions.

        Parameters
        ----------
        bev_pts:
            ``(M, 3)`` float array of ``[bev_x_px, bev_y_px, track_id]``
            as returned by
            :func:`~bev.pipeline.visualizer.project_vehicles`.
            May be an empty ``(0, 3)`` array.

        Returns
        -------
        dict
            ``{track_id: speed_kmh}`` for every currently active track.
            Speed is EMA-smoothed.
        """
        active_ids: set[int] = set()

        for row in bev_pts:
            x_px, y_px, tid = float(row[0]), float(row[1]), int(row[2])
            active_ids.add(tid)

            x_m, y_m = self._cal.px_to_m(x_px, y_px)
            z = np.array([x_m, y_m], dtype=np.float64)

            if tid not in self._filters:
                # First observation for this track — initialise filter
                self._filters[tid] = CAKalmanFilter(
                    x_m, y_m,
                    dt=self._dt,
                    sigma_a=self._sigma_a,
                    sigma_obs=self._sigma_obs,
                )
                self._ema_speed[tid] = 0.0
                self._stale[tid] = 0
            else:
                self._filters[tid].predict()
                self._filters[tid].update(z)
                self._stale[tid] = 0

            raw_kmh = self._filters[tid].speed_kmh
            prev = self._ema_speed[tid]
            self._ema_speed[tid] = self._alpha * raw_kmh + (1.0 - self._alpha) * prev

        # ── Age and prune stale filters ────────────────────────────────
        for tid in list(self._filters.keys()):
            if tid not in active_ids:
                self._stale[tid] += 1
                if self._stale[tid] > _STALE_TTL:
                    del self._filters[tid]
                    del self._ema_speed[tid]
                    del self._stale[tid]

        return dict(self._ema_speed)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_speed_kmh(self, track_id: int) -> Optional[float]:
        """Return the latest EMA-smoothed speed for *track_id*, or None."""
        return self._ema_speed.get(track_id)

    def get_velocity_mps(self, track_id: int) -> Optional[np.ndarray]:
        """Return the Kalman-filtered velocity vector [vx, vy] in m/s."""
        kf = self._filters.get(track_id)
        return kf.velocity_mps if kf is not None else None

    def get_heading_deg(self, track_id: int) -> Optional[float]:
        """Return the Kalman heading angle (0° forward, 90° right)."""
        kf = self._filters.get(track_id)
        return kf.heading_deg if kf is not None else None

    def active_track_ids(self) -> set:
        """Return the set of currently tracked IDs."""
        return set(self._filters.keys())

    def reset(self) -> None:
        """Clear all filters (call between unrelated video clips)."""
        self._filters.clear()
        self._ema_speed.clear()
        self._stale.clear()
