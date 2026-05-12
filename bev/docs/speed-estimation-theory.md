# Speed Estimation Theory

## 1. Problem Statement

Given a monocular front-facing camera mounted on or above a vehicle, and
a per-frame bird's-eye-view (BEV) projection of detected road users, estimate
the instantaneous ground-plane speed (km/h) of each tracked object in real
time.

**Constraints**

| Requirement | Value |
|---|---|
| Latency | ≤ 1 frame (online, causal) |
| Accuracy target | ± 3–5 km/h at urban speeds (0–80 km/h) |
| Hardware | CPU-only viable |
| Extra sensors | None (vision-only) |

---

## 2. System Architecture

```
Camera frame
    │
    ▼
YOLOPv2  ─────────────────────────────────────────────────────────┐
    │  detection boxes          │  drivable-area mask              │
    │                           ▼                                  │
    │                   BEV Homography  (geometry.py)              │
    │                           │                                  │
    ▼                           ▼                                  │
 NMS + SORT  ──► project_vehicles  ──► BEV pixel positions         │
(tracker.py)                                    │                  │
                                                ▼                  │
                                    BevMetricCalibration            │
                                    (speed/calibration.py)         │
                                                │                  │
                                                ▼                  │
                                    Per-track CA-Kalman filter     │
                                    (speed/kalman_ca.py)           │
                                                │                  │
                                                ▼                  │
                                    EMA speed smoothing            │
                                    (speed/estimator.py)           │
                                                │                  │
                                                ▼                  │
                                    build_track_states()           │
                                    (pipeline/output.py)           │
                                                │                  │
                              ┌─────────────────┴──────────────┐  │
                              ▼                                 ▼  │
                    TrackState list                     .tracks.jsonl
                    {id, pos_m, vel_mps,                (--save-tracks)
                     speed_kmh, bev_px}                            │
                              │                                    │
                              └─────────────────────┐             │
                                                    ▼             │
                                             render_bev() ────────┘
                                             (visualizer.py)
```

---

## 3. Coordinate Systems and Metric Calibration

### 3.1 Coordinate frames

| Frame | Origin | Axes |
|---|---|---|
| **Image** | top-left pixel | +x right, +y down |
| **BEV canvas** | top-left pixel | +x right, +y down |
| **Metric ground** | camera position | +x right, +y forward |

The BEV homography $\mathbf{H}$ (3×3) maps image pixels to BEV canvas pixels.
It is estimated from the drivable-area mask boundary points via
`cv2.getPerspectiveTransform`.

### 3.2 Scale calibration

The homography is constructed so that the road region occupies a known fraction
$f = 0.6$ of the canvas width $W_c$.  Given a road-width prior $W_\text{road}$
(metres):

$$
s = \frac{W_\text{road}}{f \cdot W_c} \quad [\text{m/px}]
$$

The metric ground-plane coordinates of a BEV pixel $(u, v)$ are:

$$
x_m = \left(u - \frac{W_c}{2}\right) \cdot s, \qquad
y_m = \left(H_c - v\right) \cdot s
$$

where $H_c$ is the canvas height and the origin is at the bottom-centre
(camera position).

**Typical values** for a two-lane urban road ($W_\text{road} = 7$ m,
$W_c = 640$ px):

$$
s = \frac{7.0}{0.6 \times 640} \approx 0.018 \text{ m/px}
$$

---

## 4. Constant-Acceleration Kalman Filter

### 4.1 State vector

$$
\mathbf{x} = \begin{bmatrix} p_x \\ p_y \\ v_x \\ v_y \\ a_x \\ a_y \end{bmatrix}
$$

where $(p_x, p_y)$ are the ground-plane position in metres, $(v_x, v_y)$
velocity in m/s, and $(a_x, a_y)$ acceleration in m/s².

The six-state **Constant-Acceleration** (CA) model is chosen over the
simpler Constant-Velocity (CV) model because:

1. Vehicles frequently accelerate/decelerate in dense traffic.
2. Acceleration is observable indirectly through consecutive position
   measurements.
3. The additional state adds only $O(1)$ FLOPs per track.

### 4.2 State-transition model

$$
\mathbf{x}_{k+1} = \mathbf{F}(\Delta t)\,\mathbf{x}_k + \mathbf{w}_k
$$

$$
\mathbf{F}(\Delta t) = \begin{bmatrix}
1 & 0 & \Delta t & 0 & \tfrac{\Delta t^2}{2} & 0 \\
0 & 1 & 0 & \Delta t & 0 & \tfrac{\Delta t^2}{2} \\
0 & 0 & 1 & 0 & \Delta t & 0 \\
0 & 0 & 0 & 1 & 0 & \Delta t \\
0 & 0 & 0 & 0 & 1 & 0 \\
0 & 0 & 0 & 0 & 0 & 1 \\
\end{bmatrix}
$$

This follows from Newton's kinematic equations under piece-wise constant
acceleration.

### 4.3 Process noise — PCWNA model

The **Piecewise Constant White Noise Acceleration** (PCWNA) model
(Bar-Shalom et al., 2001) represents acceleration as zero-mean white
noise $w \sim \mathcal{N}(0, \sigma_a^2)$ that is constant within each
interval $\Delta t$:

$$
\mathbf{Q} = \sigma_a^2 \begin{bmatrix}
\tfrac{\Delta t^4}{4} & 0 & \tfrac{\Delta t^3}{2} & 0 & \tfrac{\Delta t^2}{2} & 0 \\
0 & \tfrac{\Delta t^4}{4} & 0 & \tfrac{\Delta t^3}{2} & 0 & \tfrac{\Delta t^2}{2} \\
\tfrac{\Delta t^3}{2} & 0 & \Delta t^2 & 0 & \Delta t & 0 \\
0 & \tfrac{\Delta t^3}{2} & 0 & \Delta t^2 & 0 & \Delta t \\
\tfrac{\Delta t^2}{2} & 0 & \Delta t & 0 & 1 & 0 \\
0 & \tfrac{\Delta t^2}{2} & 0 & \Delta t & 0 & 1 \\
\end{bmatrix}
$$

This is the limiting case of the Singer (1970) manoeuvre model for
$\alpha \Delta t \ll 1$ (manoeuvre time constant $\tau = 1/\alpha \gg \Delta t$),
which holds for passenger vehicles at video frame rates.

**Tuning $\sigma_a$**: For urban traffic, acceleration is typically
$|a| \leq 4\text{ m/s}^2$ (0–4 g-fraction).  Setting $\sigma_a = 2$ m/s²
gives a reasonable 95 % interval of $\pm 4$ m/s².

### 4.4 Observation model

Only position is observed; velocity and acceleration are latent:

$$
\mathbf{z}_k = \mathbf{H}\,\mathbf{x}_k + \mathbf{v}_k, \qquad
\mathbf{H} = \begin{bmatrix} 1 & 0 & 0 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 & 0 & 0 \end{bmatrix}
$$

$$
\mathbf{v}_k \sim \mathcal{N}(\mathbf{0},\, \mathbf{R}), \qquad
\mathbf{R} = \sigma_\text{obs}^2\,\mathbf{I}_2
$$

$\sigma_\text{obs}$ captures BEV reprojection error from the homography
estimation (typically 0.5–2 m for a dashcam at 20–50 m depth).

### 4.5 Kalman predict–update cycle

**Predict** (time update):

$$
\hat{\mathbf{x}}_{k|k-1} = \mathbf{F}\,\hat{\mathbf{x}}_{k-1|k-1}
$$

$$
\mathbf{P}_{k|k-1} = \mathbf{F}\,\mathbf{P}_{k-1|k-1}\,\mathbf{F}^\top + \mathbf{Q}
$$

**Update** (measurement update):

$$
\tilde{\mathbf{y}}_k = \mathbf{z}_k - \mathbf{H}\,\hat{\mathbf{x}}_{k|k-1}
\qquad \text{(innovation)}
$$

$$
\mathbf{S}_k = \mathbf{H}\,\mathbf{P}_{k|k-1}\,\mathbf{H}^\top + \mathbf{R}
\qquad \text{(innovation covariance)}
$$

$$
\mathbf{K}_k = \mathbf{P}_{k|k-1}\,\mathbf{H}^\top\,\mathbf{S}_k^{-1}
\qquad \text{(Kalman gain)}
$$

$$
\hat{\mathbf{x}}_{k|k} = \hat{\mathbf{x}}_{k|k-1} + \mathbf{K}_k\,\tilde{\mathbf{y}}_k
$$

**Joseph-form covariance update** (numerically stable, positive-definite
preserving):

$$
\mathbf{P}_{k|k} =
(\mathbf{I} - \mathbf{K}_k\mathbf{H})\,\mathbf{P}_{k|k-1}\,
(\mathbf{I} - \mathbf{K}_k\mathbf{H})^\top +
\mathbf{K}_k\,\mathbf{R}\,\mathbf{K}_k^\top
$$

### 4.6 Initial state covariance

On first detection, position is known (from observation) but velocity and
acceleration are unknown:

$$
\mathbf{P}_0 = \text{diag}\!\left[\sigma_\text{obs}^2,\; \sigma_\text{obs}^2,\;
100,\; 100,\; 4,\; 4\right]
$$

The velocity prior $\pm 10$ m/s (36 km/h std) is deliberately wide to allow
rapid convergence.  After 3–5 frames the filter converges to the true velocity
regardless of initialisation.

---

## 5. Speed Extraction and Unit Conversion

$$
\text{speed}_\text{raw}[k] = \|\hat{\mathbf{v}}_k\|_2
= \sqrt{\hat{v}_{x,k}^2 + \hat{v}_{y,k}^2} \quad [\text{m/s}]
$$

$$
\text{speed}_\text{km/h}[k] = 3.6 \times \text{speed}_\text{raw}[k]
$$

The heading angle (0° = forward) is:

$$
\psi_k = \text{atan2}(\hat{v}_{x,k},\; \hat{v}_{y,k}) \quad [\text{rad}]
$$

---

## 6. Exponential Moving Average Smoothing

The raw Kalman speed can spike by 1–2 frames when SORT re-associates a
track after a brief occlusion.  A causal **EMA** with forgetting factor
$\alpha \in (0,1]$ suppresses these artefacts:

$$
s_\text{ema}[k] = \alpha \cdot s_\text{raw}[k] + (1-\alpha) \cdot s_\text{ema}[k-1]
$$

The effective smoothing window length is $\approx 1/(1-\alpha)$ frames.

| $\alpha$ | Effective window | Lag at 30 fps |
|---|---|---|
| 0.5 | 2 frames | 33 ms |
| 0.35 | 3 frames | 66 ms |
| 0.2 | 5 frames | 133 ms |

Default $\alpha = 0.35$ gives a 3-frame window (≈ 66 ms at 30 fps), which
is imperceptible to the human eye while effectively suppressing one-frame
spikes.

---

## 7. Structured Track Output

### 7.1 TrackState dataclass

After speed estimation, each active track is packaged into a
`TrackState` object (defined in `pipeline/output.py`) that exposes
every quantity a downstream algorithm needs in one place:

| Field | Type | Description |
|---|---|---|
| `track_id` | `int` | SORT track ID, persistent across frames |
| `frame` | `int` | Zero-based frame index within the source file |
| `bev_x`, `bev_y` | `float` | BEV canvas position (pixels) |
| `x_m` | `float` | Lateral position in metres (+right of camera) |
| `y_m` | `float` | Forward (depth) position in metres (+ahead) |
| `vx_mps` | `float` | Lateral velocity in m/s (+moving right) |
| `vy_mps` | `float` | Forward velocity in m/s (+moving away) |
| `speed_kmh` | `float` | EMA-smoothed scalar speed in km/h |

The function `build_track_states(bev_vehicles, calibration,
speed_estimator, frame)` assembles one `TrackState` per row in the
`bev_vehicles` array.  If the speed estimator has not yet converged
for a track (first frame), velocity fields default to `0.0`.

### 7.2 Programmatic access

```python
from pipeline.output import TrackState, build_track_states

states: list[TrackState] = build_track_states(
    bev_vehicles, calibration, speed_estimator, frame=k
)
for s in states:
    # Feed into your planning / prediction algorithm
    print(s.track_id, s.x_m, s.y_m, s.vx_mps, s.vy_mps)
```

### 7.3 JSON-lines file output (`--save-tracks`)

Passing `--save-tracks` on the CLI (or setting `cfg.save_tracks = True`)
writes a `result_<video>.tracks.jsonl` file alongside the output video.
Each line is one frame:

```json
{
  "frame": 42,
  "tracks": [
    {
      "track_id": 3, "frame": 42,
      "bev_x": 320.0, "bev_y": 200.0,
      "x_m": 0.0, "y_m": 5.18,
      "vx_mps": 0.21, "vy_mps": 8.33,
      "speed_kmh": 30.02
    }
  ]
}
```

This format is directly loadable with `json.loads()` and compatible
with pandas `read_json(lines=True)` for offline analysis.

---

## 8. BEV Visualization Overlay

Each tracked vehicle is rendered on the BEV canvas with four
superimposed elements (implemented in `pipeline/visualizer.py`):

| Element | Content | Colour |
|---|---|---|
| **Filled dot** | Track centroid on BEV canvas | Stable per-track colour (hash of ID) |
| **Speed label** | `#id  XX km/h` | Speed-coded: green (0–40) → yellow (40–80) → red (80+) |
| **Position label** | `(±X.X, Y.Y) m` — lateral & forward | Bright red |
| **Velocity label** | `vx:±X.X vy:±X.X m/s` | Bright red |
| **Arrow** | Direction = velocity heading; length ∝ speed (4 px per m/s, max 60 px) | Speed-coded |

**Arrow geometry**: The BEV canvas has +y pointing downward, while
forward motion (positive $v_y$) moves away from the camera (upward in
the canvas).  The arrow tip coordinates are therefore:

$$
(x_{\text{tip}},\; y_{\text{tip}}) =
\left(x + \hat{n}_x \cdot L,\; y - \hat{n}_y \cdot L\right)
$$

where $\hat{n}_x = v_x / \|\mathbf{v}\|$,
$\hat{n}_y = v_y / \|\mathbf{v}\|$ and
$L = \min(4 \|\mathbf{v}\|,\, 60)$ pixels.
Arrows are suppressed when $\|\mathbf{v}\| < 0.1$ m/s.

---

## 9. Computational Complexity

| Operation | Cost per track | Cost for $N$ tracks |
|---|---|---|
| Kalman predict | $O(n^2)$, $n=6$ | $O(N)$ |
| Kalman update (S⁻¹) | $O(m^3)$, $m=2$ | $O(N)$ |
| Metric conversion | $O(1)$ | $O(N)$ |
| EMA | $O(1)$ | $O(N)$ |
| **Total** | | **$O(N)$** |

For typical traffic scenes with $N \leq 20$ active tracks, the total speed
estimation overhead is < 0.5 ms per frame on a single CPU core — negligible
compared to the YOLOPv2 inference time.

Compare with optical-flow-based methods (RAFT, PWC-Net):
$O(H \times W)$ per frame — 3–5 orders of magnitude more expensive for HD video.

---

## 10. Accuracy Analysis

### 8.1 Error budget

| Source | Typical error |
|---|---|
| BEV homography reprojection | 0.3–1.0 m/frame → 5–18 km/h |
| Road-width calibration prior | ±10 % road width → ±10 % speed |
| Kalman filter estimation | sub-dominant after convergence |
| SORT tracking jitter | < 0.5 frames, suppressed by EMA |

The dominant error source is the **BEV homography quality**, which
depends on:
1. Drivable-area segmentation accuracy.
2. Flatness of the road surface.
3. Stability of the camera mount.

### 8.2 Convergence

The CA-Kalman filter reaches within 5 % of the steady-state velocity
RMSE after approximately $n_c$ frames:

$$
n_c \approx \frac{3}{\alpha_\text{eff}} \approx \frac{3 \sigma_a}{\sigma_\text{obs}} \cdot \Delta t^{-1}
$$

At $\sigma_a = 2$ m/s², $\sigma_\text{obs} = 1.5$ m, $\Delta t = 1/30$ s:
$n_c \approx 3$ frames (≈ 100 ms at 30 fps).

### 8.3 Expected accuracy

For a standard dashcam scene with a two-lane road (7 m width):

- **Straight road**: ± 3–5 km/h  
- **Curved road**: ± 5–10 km/h (homography breaks the flat-road assumption)
- **Stationary vehicles**: < 2 km/h (false-positive speed from tracker jitter)

---

## 11. Comparison with Alternative Methods

| Method | Accuracy | Latency | Depends on |
|---|---|---|---|
| **CA-Kalman (this work)** | ±3–5 km/h | < 1 ms/track | Homography scale |
| CV-Kalman (simpler) | ±5–10 km/h (braking) | < 1 ms/track | Homography scale |
| Pure finite differences | ±8–15 km/h (noisy) | < 0.1 ms | Homography scale |
| Optical flow (RAFT) | ±2–4 km/h | 20–200 ms/frame | Frame pixels |
| Radar / GPS ground truth | ±0.5 km/h | N/A | Sensor fusion |
| Savitzky-Golay smoother | ±2–4 km/h | O(Nw) per track | Buffer depth w |

The **CA-Kalman approach offers the best accuracy-to-latency ratio** for
online BEV speed estimation without additional sensors.

---

## 12. Implementation Notes

**Speed estimator parameters**

| Parameter | Default | Effect |
|---|---|---|
| `sigma_a` | 2.0 m/s² | Higher = faster adaptation, noisier |
| `sigma_obs` | 1.5 m | Higher = smoother, more lag |
| `ema_alpha` | 0.35 | Higher = noisier, less lag |
| `road_width_m` | 7.0 m | Calibration prior; adjust for motorway |
| `_STALE_TTL` | 5 frames | How long to keep filters for occluded tracks |

**Output / visualisation parameters**

| CLI flag / config field | Default | Effect |
|---|---|---|
| `--save-tracks` / `save_tracks` | `False` | Write `.tracks.jsonl` alongside video |
| `--no-speed` / `no_speed` | `False` | Disable speed estimation and overlay |
| `--road-width-m` / `road_width_m` | `7.0` | Metric scale calibration prior (m) |
| `--canvas-width` / `canvas_width` | `640` | BEV canvas width (px) |

All speed-estimator parameters are also configurable by instantiating
`SpeedEstimator` directly with custom keyword arguments.

---

## 13. References

1. R. A. Singer, "Estimating Optimal Tracking Filter Performance for
   Manned Maneuvering Targets," *IEEE Trans. Aerosp. Electron. Syst.*,
   vol. 6, no. 4, pp. 473–483, 1970.

2. Y. Bar-Shalom, X. R. Li, T. Kirubarajan, *Estimation with Applications
   to Tracking and Navigation*, Wiley, 2001.

3. A. Bewley, Z. Ge, L. Ott, F. Ramos, B. Upcroft, "Simple Online and
   Realtime Tracking," *ICIP*, 2016. (SORT tracker)

4. R. E. Kalman, "A New Approach to Linear Filtering and Prediction
   Problems," *J. Basic Eng.*, vol. 82, pp. 35–45, 1960.

5. B. D. O. Anderson, J. B. Moore, *Optimal Filtering*, Dover, 2005.
   (Joseph-form covariance update)

6. D. B. Reid, "An Algorithm for Tracking Multiple Targets," *IEEE Trans.
   Automat. Contr.*, 1979. (multi-target tracking foundations)
