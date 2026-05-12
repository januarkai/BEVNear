"""Constant-Acceleration Kalman Filter for metric BEV tracking.

State vector
------------
    x = [px, py, vx, vy, ax, ay]ᵀ

    px, py  — lateral and forward position on the ground plane (metres)
    vx, vy  — velocity components (m/s)
    ax, ay  — acceleration components (m/s²)

Process noise — Piecewise Constant White Noise Acceleration (PCWNA)
-------------------------------------------------------------------
Acceleration is modelled as piecewise constant between samples and driven
by zero-mean white noise w ~ N(0, σ_a²).  The resulting Q matrix is:

    Q = σ_a² · Γ Γᵀ   where  Γ = [dt²/2, 0, dt, 0, 1, 0]ᵀ (x-axis)
                              and  Γ = [0, dt²/2, 0, dt, 0, 1]ᵀ (y-axis)

This is the limiting case of the Singer (1970) model for large maneuver
time constants (τ >> dt, i.e. smooth driving), and is the standard model
used in Bar-Shalom et al., "Estimation with Applications to Tracking and
Navigation", Wiley 2001.

For vehicle dynamics at 25–30 fps the PCWNA approximation is optimal:
  - Vehicle acceleration changes on the order of 0.5–2 s (braking, lane
    changes), far longer than one frame interval (≈ 33 ms at 30 fps).
  - The exact Singer model converges to PCWNA in this regime.

Measurement noise
-----------------
    z = [px_obs, py_obs]   (position only — velocity is latent)
    R = diag(σ_obs², σ_obs²)

σ_obs captures BEV reprojection error.  A value of 1–2 m is appropriate
for typical dashcam geometry at 30–60 m depth.

References
----------
- R. A. Singer, "Estimating Optimal Tracking Filter Performance for Manned
  Maneuvering Targets," IEEE Trans. Aerosp. Electron. Syst., 1970.
- Y. Bar-Shalom, X. R. Li, T. Kirubarajan, "Estimation with Applications
  to Tracking and Navigation," Wiley, 2001.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np


class CAKalmanFilter:
    """6-state Constant-Acceleration Kalman filter in metric BEV space.

    Parameters
    ----------
    x0, y0:
        Initial position in metres.
    dt:
        Sample interval in seconds (1 / fps).
    sigma_a:
        Acceleration process-noise standard deviation (m/s²).
        Typical range: 1.0–4.0 for passenger vehicles.
    sigma_obs:
        Observation noise standard deviation in metres.
        Set to the expected BEV reprojection accuracy (default 1.5 m).
    """

    _N: int = 6   # state dimension
    _M: int = 2   # observation dimension

    def __init__(
        self,
        x0: float,
        y0: float,
        dt: float,
        sigma_a: float = 2.0,
        sigma_obs: float = 1.5,
    ) -> None:
        self._dt = dt

        # ── State vector: [px, py, vx, vy, ax, ay] ────────────────────
        self.x: np.ndarray = np.array(
            [x0, y0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64
        )

        # ── State covariance P ─────────────────────────────────────────
        # Positions:     σ_obs²   (known from first measurement)
        # Velocities:    (10 m/s)² = 100  (wide prior, ~36 km/h std)
        # Accelerations: (2 m/s²)²  = 4   (reasonable vehicle prior)
        self.P: np.ndarray = np.diag(
            [sigma_obs**2, sigma_obs**2,
             100.0,         100.0,
             4.0,           4.0]
        )

        # ── State-transition matrix F(dt) ─────────────────────────────
        self.F: np.ndarray = self._make_F(dt)

        # ── Observation matrix H (observe px, py only) ─────────────────
        self.H: np.ndarray = np.zeros((2, 6), dtype=np.float64)
        self.H[0, 0] = 1.0  # px
        self.H[1, 1] = 1.0  # py

        # ── Process noise Q — PCWNA model ──────────────────────────────
        self.Q: np.ndarray = self._make_Q(dt, sigma_a)

        # ── Measurement noise R ────────────────────────────────────────
        self.R: np.ndarray = np.diag(
            [sigma_obs**2, sigma_obs**2]
        )

        # Pre-compute (H P Hᵀ + R)⁻¹ will be done per-step; store I₆ for
        # Joseph-form update (numerically stable)
        self._I6: np.ndarray = np.eye(6, dtype=np.float64)

    # ------------------------------------------------------------------
    # Kalman predict
    # ------------------------------------------------------------------

    def predict(self) -> np.ndarray:
        """Propagate state and covariance by one time step.

        Returns the predicted state vector (for inspection only; the object
        updates its internal state in-place).
        """
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    # ------------------------------------------------------------------
    # Kalman update
    # ------------------------------------------------------------------

    def update(self, z: np.ndarray) -> np.ndarray:
        """Incorporate a position observation z = [px_obs, py_obs].

        Uses the Joseph-form covariance update for numerical stability:
            P_k = (I - KH) P_{k|k-1} (I - KH)ᵀ + K R Kᵀ

        Returns the updated state vector.
        """
        y = z - self.H @ self.x                     # innovation
        S = self.H @ self.P @ self.H.T + self.R     # innovation covariance
        K = self.P @ self.H.T @ np.linalg.inv(S)   # Kalman gain

        self.x = self.x + K @ y

        # Joseph-form for covariance (symmetric, PSD-preserving)
        IKH = self._I6 - K @ self.H
        self.P = IKH @ self.P @ IKH.T + K @ self.R @ K.T

        return self.x

    # ------------------------------------------------------------------
    # Speed / velocity accessors
    # ------------------------------------------------------------------

    @property
    def velocity_mps(self) -> np.ndarray:
        """Velocity vector [vx, vy] in m/s."""
        return self.x[2:4].copy()

    @property
    def speed_mps(self) -> float:
        """Scalar speed in m/s (Euclidean norm of velocity vector)."""
        vx, vy = float(self.x[2]), float(self.x[3])
        return math.sqrt(vx * vx + vy * vy)

    @property
    def speed_kmh(self) -> float:
        """Scalar speed in km/h."""
        return self.speed_mps * 3.6

    @property
    def heading_deg(self) -> float:
        """Heading angle in degrees (0° = forward / +Y, 90° = right / +X)."""
        vx, vy = float(self.x[2]), float(self.x[3])
        return math.degrees(math.atan2(vx, vy))

    @property
    def position_m(self) -> np.ndarray:
        """Current filtered position [px, py] in metres."""
        return self.x[:2].copy()

    # ------------------------------------------------------------------
    # Factory helpers for F and Q
    # ------------------------------------------------------------------

    @staticmethod
    def _make_F(dt: float) -> np.ndarray:
        """Build the 6×6 kinematic state-transition matrix for step dt."""
        dt2 = 0.5 * dt * dt
        # State order: [px, py, vx, vy, ax, ay]
        # px_new = px + vx*dt + ax*dt²/2
        # vx_new = vx + ax*dt
        # ax_new = ax
        return np.array([
            [1.0, 0.0, dt,  0.0, dt2, 0.0],
            [0.0, 1.0, 0.0, dt,  0.0, dt2],
            [0.0, 0.0, 1.0, 0.0, dt,  0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, dt ],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)

    @staticmethod
    def _make_Q(dt: float, sigma_a: float) -> np.ndarray:
        """Build PCWNA process-noise covariance Q.

        Derived by treating acceleration as piecewise-constant white noise
        with variance σ_a² per step:

            Q = σ_a² · Γ_x Γ_xᵀ ⊕ σ_a² · Γ_y Γ_yᵀ

        where Γ_x acts on [px, vx, ax] at indices [0, 2, 4] and
              Γ_y acts on [py, vy, ay] at indices [1, 3, 5].
        """
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt

        Q = np.zeros((6, 6), dtype=np.float64)

        # x-axis block (indices 0, 2, 4)
        Q[0, 0] = dt4 / 4;  Q[0, 2] = dt3 / 2;  Q[0, 4] = dt2 / 2
        Q[2, 0] = dt3 / 2;  Q[2, 2] = dt2;       Q[2, 4] = dt
        Q[4, 0] = dt2 / 2;  Q[4, 2] = dt;        Q[4, 4] = 1.0

        # y-axis block (indices 1, 3, 5)
        Q[1, 1] = dt4 / 4;  Q[1, 3] = dt3 / 2;  Q[1, 5] = dt2 / 2
        Q[3, 1] = dt3 / 2;  Q[3, 3] = dt2;       Q[3, 5] = dt
        Q[5, 1] = dt2 / 2;  Q[5, 3] = dt;        Q[5, 5] = 1.0

        return Q * (sigma_a ** 2)
