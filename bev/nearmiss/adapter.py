"""Online near-miss adapter for the BEV pipeline.

Wraps :class:`~Algorithm.stochastic_predictor.StochasticPredictor` (Monte Carlo
SSM fusion) as a per-frame, stateless-looking API.  Each call to
:meth:`NearMissAdapter.update` takes the current frame's track states, converts
them to the Simulator's ego-centric coordinate frame, runs the stochastic
predictor, and returns a :class:`NearMissResult` for every active track.

Coordinate mapping is handled in :mod:`nearmiss.bridge`.
"""
from __future__ import annotations

import sys
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

from pipeline.output import TrackState
from nearmiss.bridge import track_states_to_frame

# ── Simulator imports (path is patched by bridge.py on first import) ────────
_SIM_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "Simulator")
)
if _SIM_ROOT not in sys.path:
    sys.path.insert(0, _SIM_ROOT)

# Use package imports so relative imports inside Algorithm modules work.
# Simulator __init__ files are made headless-safe in this workspace.
from Algorithm.stochastic_predictor import StochasticPredictor
from Algorithm.near_miss_predictor import ConflictType, PredictionResult
from Utils.config import (
    RiskLevel,
    SimulationConfig,
    SSMThresholds,
    DEFAULT_SIMULATION_CONFIG,
)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class NearMissResult:
    """Near-miss prediction result for one tracked object at one frame.

    Attributes
    ----------
    track_id:
        SORT track ID (same as :attr:`~pipeline.output.TrackState.track_id`).
    risk_level:
        :class:`~Utils.config.RiskLevel` enum: SAFE / WARNING / NEAR_MISS / COLLISION.
    ponm:
        Probability of Near Miss in [0, 1] (the Monte Carlo confidence score).
    conflict_type:
        Detected conflict geometry (REAR_END, LANE_CHANGE, CUTOFF, BROADSIDE,
        RIGHT_OF_WAY, or NONE).
    ttc:
        Expected Time to Collision in seconds, or ``None`` if no collision
        trajectory detected.
    drac:
        Expected Deceleration Rate to Avoid Collision (m/s²), or ``None``.
    is_near_miss:
        ``True`` when ``ponm`` exceeds the significance threshold (default 0.4).
    warning_message:
        Human-readable risk string, e.g. ``"PoNM: 0.63"``.
    """

    track_id: int
    risk_level: RiskLevel
    ponm: float           # Probability of Near Miss  [0, 1]
    conflict_type: ConflictType
    ttc: Optional[float]
    drac: Optional[float]
    is_near_miss: bool
    warning_message: str

    @property
    def risk_label(self) -> str:
        """Short display string for overlay rendering."""
        return self.risk_level.name  # e.g. "NEAR_MISS"

    @property
    def risk_color_bgr(self) -> tuple[int, int, int]:
        """BGR colour for the risk overlay."""
        return _RISK_BGR[self.risk_level]


# ---------------------------------------------------------------------------
# Colour map
# ---------------------------------------------------------------------------

_RISK_BGR: dict[RiskLevel, tuple[int, int, int]] = {
    RiskLevel.SAFE:       (0,   200,   0),   # green
    RiskLevel.WARNING:    (0,   200, 255),   # yellow
    RiskLevel.NEAR_MISS:  (0,   100, 255),   # orange
    RiskLevel.COLLISION:  (0,     0, 255),   # red
}


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

class NearMissAdapter:
    """Online per-frame near-miss predictor.

    Parameters
    ----------
    fps:
        Video frame rate.  Used to convert frame index to timestamp.
    num_samples:
        Monte Carlo sample count per object per frame.  Higher values give
        smoother PoNM but increase CPU cost linearly.  Default 30 is < 1 ms
        per track on a modern CPU core.
    sigma_pos:
        Position uncertainty (metres) injected per Monte Carlo sample.
    sigma_vel:
        Velocity uncertainty (m/s) injected per Monte Carlo sample.
    thresholds:
        :class:`~Utils.config.SSMThresholds` override.  ``None`` uses defaults.
    sim_config:
        :class:`~Utils.config.SimulationConfig` override.  ``None`` uses defaults.
    """

    def __init__(
        self,
        fps: float = 30.0,
        num_samples: int = 30,
        sigma_pos: float = 0.5,
        sigma_vel: float = 1.0,
        thresholds: Optional[SSMThresholds] = None,
        sim_config: Optional[SimulationConfig] = None,
    ) -> None:
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        self._fps = fps
        self._thresholds = thresholds or SSMThresholds()
        self._sim_config = sim_config or DEFAULT_SIMULATION_CONFIG

        self._predictor = StochasticPredictor(
            config=self._sim_config,
            thresholds=self._thresholds,
        )
        self._predictor.num_samples = num_samples
        self._predictor.pos_uncertainty_std = sigma_pos
        self._predictor.vel_uncertainty_std = sigma_vel

        self._frame_counter: int = 0

    # ------------------------------------------------------------------
    # Primary interface
    # ------------------------------------------------------------------

    def update(
        self,
        track_states: List[TrackState],
        ego_speed_mps: float = 0.0,
        ego_lateral_mps: float = 0.0,
    ) -> Dict[int, NearMissResult]:
        """Run one frame of near-miss prediction.

        Parameters
        ----------
        track_states:
            Per-frame track list from ``build_track_states()``.
        ego_speed_mps:
            Ego vehicle forward speed in m/s.  Use
            ``speed_estimator.get_speed_kmh(EGO_ID) / 3.6`` if available,
            or leave at 0.0 for dashcam scenes where the road appears to
            move and relative velocities are already in the Kalman state.
        ego_lateral_mps:
            Ego lateral velocity in m/s (usually 0.0 for straight driving).

        Returns
        -------
        dict
            ``{track_id: NearMissResult}`` for every track in *track_states*.
        """
        if not track_states:
            self._frame_counter += 1
            return {}

        timestamp = self._frame_counter / self._fps
        frame_data = track_states_to_frame(
            track_states,
            ego_vx_mps=ego_lateral_mps,
            ego_vy_mps=ego_speed_mps,
            frame_id=self._frame_counter,
            timestamp=timestamp,
        )

        results: Dict[int, NearMissResult] = {}
        for obj in frame_data.objects:
            pred: PredictionResult = self._predictor.predict_single_object_stochastic(
                frame_data, obj
            )
            results[obj.object_id] = NearMissResult(
                track_id=obj.object_id,
                risk_level=pred.risk_level,
                ponm=float(pred.confidence),
                conflict_type=pred.conflict_type,
                ttc=pred.ttc,
                drac=pred.drac,
                is_near_miss=pred.is_near_miss,
                warning_message=pred.warning_message,
            )

        self._frame_counter += 1
        return results

    def reset(self) -> None:
        """Reset frame counter (call between unrelated clips)."""
        self._frame_counter = 0
