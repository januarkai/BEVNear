"""BEV pixel → metric ground-plane calibration.

The BEV homography in geometry.py maps image pixels to a canvas whose
road region occupies a known fraction of the canvas width.  Given a
road-width prior (in metres) we can convert any BEV canvas pixel to a
metric coordinate on the ground plane.

Coordinate conventions
----------------------
- Origin  : bottom-centre of the BEV canvas  (nearest road point to camera)
- +X axis : left → right (lateral)
- +Y axis : bottom → top (forward / depth, increasing with distance)

These match the convention used in most autonomous-driving datasets
(nuScenes, Waymo) for the front-camera ground frame.
"""
from __future__ import annotations

from typing import Tuple


class BevMetricCalibration:
    """Bidirectional converter between BEV canvas pixels and metric metres.

    Parameters
    ----------
    canvas_w, canvas_h:
        BEV canvas dimensions in pixels (must match the values passed to
        :func:`~bev.pipeline.geometry.compute_bev_homography`).
    road_width_m:
        Assumed total road width in metres.  For a two-lane road the
        standard value is 2 × 3.5 m = 7.0 m.  Adjust for wider roads
        (motorway: 3–4 lanes × 3.5 m) when known.
    road_fraction:
        Fraction of the canvas width occupied by the road region.
        Derived from ``geometry.py`` where ``margin_x = canvas_w × 0.2``
        on each side, so the road spans 0.6 of the canvas width.
    """

    def __init__(
        self,
        canvas_w: int,
        canvas_h: int,
        road_width_m: float = 7.0,
        road_fraction: float = 0.6,
    ) -> None:
        road_px_w = canvas_w * road_fraction
        # Scale is isotropic: same m/px for both axes (orthographic BEV)
        self.m_per_px: float = road_width_m / road_px_w
        self.canvas_w: int = canvas_w
        self.canvas_h: int = canvas_h
        # Origin in canvas pixels (bottom-centre)
        self._ox: float = canvas_w / 2.0
        self._oy: float = float(canvas_h)

    # ------------------------------------------------------------------
    # Forward conversion: pixel → metric
    # ------------------------------------------------------------------

    def px_to_m(self, x_px: float, y_px: float) -> Tuple[float, float]:
        """Convert a BEV canvas pixel to metric ground-plane coordinates.

        Returns
        -------
        (x_m, y_m) :
            Lateral (x) and forward (y) distances from the camera position
            in metres.  Positive y means further ahead, positive x means
            to the right.
        """
        x_m = (x_px - self._ox) * self.m_per_px
        y_m = (self._oy - y_px) * self.m_per_px  # canvas y grows downward
        return x_m, y_m

    # ------------------------------------------------------------------
    # Inverse conversion: metric → pixel
    # ------------------------------------------------------------------

    def m_to_px(self, x_m: float, y_m: float) -> Tuple[float, float]:
        """Convert metric ground-plane coordinates back to BEV canvas pixels."""
        x_px = x_m / self.m_per_px + self._ox
        y_px = self._oy - y_m / self.m_per_px
        return x_px, y_px
