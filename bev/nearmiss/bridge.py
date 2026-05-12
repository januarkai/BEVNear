"""Coordinate-frame bridge: BEV pipeline  →  Simulator types.

Coordinate conventions
----------------------
BEV pipeline (metric, from speed/calibration.py)
    origin : camera / ego position (bottom-centre of BEV canvas)
    +x_m   : lateral, positive RIGHT of camera
    +y_m   : forward, positive AHEAD of camera
    vx_mps : lateral velocity (positive = moving right)
    vy_mps : forward velocity (positive = moving away / forward)

Simulator (Sources/scenario_types.py) ego-centric frame
    origin : ego vehicle centroid
    +x     : LONGITUDINAL (forward)
    +y     : LATERAL (positive LEFT)
    vx     : longitudinal velocity relative to ego (negative = approaching)
    vy     : lateral velocity relative to ego

Mapping
    sim_x  =  bev_y_m          (forward depth)
    sim_y  = -bev_x_m          (left positive = negate right-positive BEV)
    sim_vx =  bev_vy_mps - ego_vy_mps   (relative longitudinal)
    sim_vy = -bev_vx_mps                 (relative lateral, sign flip)
"""
from __future__ import annotations

import sys
import os

# Make the Simulator package importable when running from inside bev/
_SIM_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "Simulator")
)
if _SIM_ROOT not in sys.path:
    sys.path.insert(0, _SIM_ROOT)
# Add Sources/ directly so we can import scenario_types without triggering
# Sources/__init__.py (which chains into SyntheticDataGenerator → visualization → tkinter).
_SIM_SOURCES = os.path.join(_SIM_ROOT, "Sources")
if _SIM_SOURCES not in sys.path:
    sys.path.insert(0, _SIM_SOURCES)

from typing import List

from scenario_types import EgoVehicle, FrameData, TrackedObject  # direct import, no __init__
from pipeline.output import TrackState

# Default object dimensions by YOLO class index (index matches COCO-vehicle subset)
_DEFAULT_LENGTH = 4.5
_DEFAULT_WIDTH  = 1.8

# Per-class approximate dimensions (used for SSM bounding-box margin)
_CLASS_DIMS: dict[str, tuple[float, float]] = {
    "car":        (4.5, 1.8),
    "truck":      (12.0, 2.5),
    "bus":        (12.0, 2.5),
    "motorcycle": (2.2, 0.8),
    "bicycle":    (1.8, 0.6),
    "person":     (0.5, 0.5),
}


def track_states_to_frame(
    track_states: list[TrackState],
    ego_vx_mps: float,
    ego_vy_mps: float,
    frame_id: int,
    timestamp: float,
    object_class: str = "car",
) -> FrameData:
    """Convert a list of :class:`~pipeline.output.TrackState` objects to a
    :class:`~Sources.scenario_types.FrameData` in the Simulator's ego-centric frame.

    Parameters
    ----------
    track_states:
        Per-frame track list from ``build_track_states()``.
    ego_vx_mps:
        Ego lateral velocity in m/s (from IMU/GPS or assumed 0).
    ego_vy_mps:
        Ego forward velocity in m/s.  If the camera is dashcam-mounted,
        this is the vehicle speed along the road axis.  Pass the scalar
        speed for straight-road approximation.
    frame_id:
        Integer frame counter.
    timestamp:
        Frame timestamp in seconds.
    object_class:
        Default YOLO class label to use for all tracked objects when a
        per-track class is unavailable.  Affects SSM bounding-box margins.
    """
    ego = EgoVehicle(
        x=0.0, y=0.0,
        vx=ego_vy_mps,   # Simulator longitudinal = BEV forward
        vy=-ego_vx_mps,  # Simulator lateral = -BEV right
    )

    objects: List[TrackedObject] = []
    for s in track_states:
        # Map from BEV metric frame to Simulator ego-centric frame
        sim_x  =  s.y_m                       # forward depth
        sim_y  = -s.x_m                        # left positive
        sim_vx =  s.vy_mps - ego_vy_mps       # relative longitudinal velocity
        sim_vy = -s.vx_mps                     # relative lateral velocity

        cls = object_class.lower()
        length, width = _CLASS_DIMS.get(cls, (_DEFAULT_LENGTH, _DEFAULT_WIDTH))

        objects.append(TrackedObject(
            object_id=s.track_id,
            x=sim_x,
            y=sim_y,
            vx=sim_vx,
            vy=sim_vy,
            length=length,
            width=width,
            object_class=cls,
        ))

    return FrameData(
        frame_id=frame_id,
        timestamp=timestamp,
        ego=ego,
        objects=objects,
    )
