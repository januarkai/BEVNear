# Workspace Overview: BEV Near-Miss Detection System

> **Date written:** 2026-05-09  
> **Purpose:** Comprehensive reference for all files in this workspace

---

## Table of Contents

1. [Project Summary](#1-project-summary)
2. [High-Level Architecture](#2-high-level-architecture)
3. [BEV Pipeline (`bev/`)](#3-bev-pipeline-bev)
   - 3.1 [Entry Point & Configuration](#31-entry-point--configuration)
   - 3.2 [Detection](#32-detection)
   - 3.3 [Geometry & BEV Transformation](#33-geometry--bev-transformation)
   - 3.4 [Tracking](#34-tracking)
   - 3.5 [Speed Estimation](#35-speed-estimation)
   - 3.6 [Output & Visualization](#36-output--visualization)
   - 3.7 [Media Loader](#37-media-loader)
   - 3.8 [Utilities](#38-utilities)
   - 3.9 [Near-Miss Adapter](#39-near-miss-adapter)
   - 3.10 [Tests](#310-tests)
   - 3.11 [BEV Documentation](#311-bev-documentation)
4. [Simulator (`Simulator/`)](#4-simulator-simulator)
   - 4.1 [Entry Points](#41-entry-points)
   - 4.2 [Algorithm Framework](#42-algorithm-framework)
   - 4.3 [SSM Calculator](#43-ssm-calculator)
   - 4.4 [Trajectory Models](#44-trajectory-models)
   - 4.5 [Deterministic Predictor](#45-deterministic-predictor)
   - 4.6 [Stochastic Predictor](#46-stochastic-predictor)
   - 4.7 [Data Layer](#47-data-layer)
   - 4.8 [Evaluation](#48-evaluation)
   - 4.9 [Simulator Documentation](#49-simulator-documentation)
5. [Top-Level Documentation (`docs/`)](#5-top-level-documentation-docs)
6. [Previous Work (`previous/`)](#6-previous-work-previous)
7. [Full Data Flow](#7-full-data-flow)
8. [Key Technical Concepts](#8-key-technical-concepts)
9. [File Reference Table](#9-file-reference-table)

---

## 1. Project Summary

This workspace is a **Master's thesis research project** on automated near-miss detection in traffic video. It has two main components that are designed to work together:

| Component | Location | Purpose |
|-----------|----------|---------|
| **BEV Pipeline** | `bev/` | Real-time video processing — detection, tracking, speed estimation, near-miss prediction |
| **Simulator** | `Simulator/` | Synthetic data generation and evaluation of near-miss prediction algorithms |

The pipeline reconstructs a **Bird's Eye View (BEV)** of traffic from a monocular dashcam video, then estimates each vehicle's speed and computes probabilistic near-miss risk metrics. The Simulator provides the prediction algorithm (stochastic Monte Carlo) that the BEV pipeline calls at runtime, and can also run independently with synthetic data for offline evaluation.

---

## 2. High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         bev/run.py (CLI)                        │
│  ┌─────────┐  ┌───────────┐  ┌────────────┐  ┌─────────────┐  │
│  │  Media  │→ │ Detector  │→ │  Tracker   │→ │    Speed    │  │
│  │ Loader  │  │ YOLOPv2  │  │   (SORT)   │  │  Estimator  │  │
│  └─────────┘  └───────────┘  └────────────┘  └──────┬──────┘  │
│                    ↓ seg masks                        ↓         │
│               ┌──────────┐                   ┌──────────────┐  │
│               │ Geometry │ ←─ BEV homography─│  Near-Miss  │  │
│               │  (BEV H) │                   │   Adapter   │  │
│               └──────────┘                   └──────┬───────┘  │
│                                                      ↓          │
│                                          ┌─────────────────┐   │
│                                          │ Visualizer /    │   │
│                                          │ .tracks.jsonl   │   │
│                                          └─────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                                ↕ bridge.py (coordinate transform)
┌─────────────────────────────────────────────────────────────────┐
│                      Simulator/                                  │
│  ┌─────────────────────────┐   ┌──────────────────────────────┐ │
│  │  StochasticPredictor    │   │  NearMissPredictor           │ │
│  │  (Monte Carlo PoNM)     │   │  (Rule-based SSM)            │ │
│  └─────────────────────────┘   └──────────────────────────────┘ │
│  ┌─────────────────────────┐   ┌──────────────────────────────┐ │
│  │  SSMCalculator          │   │  TrajectoryModel (CV/CA/CTRV)│ │
│  │  TTC, DRAC, PET, MDR    │   │                              │ │
│  └─────────────────────────┘   └──────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. BEV Pipeline (`bev/`)

### 3.1 Entry Point & Configuration

#### `bev/run.py` — Main CLI Orchestrator

The single executable that drives the entire pipeline. Accepts CLI arguments via `argparse` and orchestrates all modules.

**CLI Arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--source` | required | Image file, video file, directory, or glob pattern |
| `--weights` | required | Path to YOLOPv2 `.pt` TorchScript weights |
| `--img-size` | 640 | Inference resolution (pixels) |
| `--conf-thres` | 0.25 | Detection confidence threshold |
| `--iou-thres` | 0.45 | NMS IoU threshold |
| `--canvas-width` | 800 | BEV canvas width in pixels |
| `--canvas-height` | 600 | BEV canvas height in pixels |
| `--road-width-m` | 7.0 | Known road width in metres (for scale calibration) |
| `--save-tracks` | False | Save track states to `.tracks.jsonl` |
| `--nearmiss-samples` | 200 | Monte Carlo samples per object |
| `--no-speed` | False | Disable speed estimation |
| `--no-nearmiss` | False | Disable near-miss prediction |

**Execution Workflow:**
1. Load YOLOPv2 TorchScript model and initialise SORT tracker
2. Iterate frames with `LoadImages`
3. For each frame: detect → NMS → rescale to original space
4. First valid frame: compute BEV homography from drivable-area mask
5. Initialise `BevMetricCalibration` and `SpeedEstimator`
6. Project vehicles to BEV → estimate speed → run near-miss prediction
7. Build `TrackState` list → optionally write to `.tracks.jsonl`
8. Render final stitched frame (front camera + BEV view side-by-side)

---

#### `bev/pipeline/config.py` — Pipeline Configuration

A single `PipelineConfig` dataclass passed through all modules, serving as the one source of truth for all tunable parameters. Fields mirror the CLI arguments above plus internal defaults.

---

#### `bev/requirements.txt`

Core runtime dependencies:

```
filterpy>=1.4.5      # Kalman filter base (used as reference)
lap>=0.4.1           # Linear assignment for SORT
numpy>=1.24
opencv-python>=4.8
scipy>=1.10
torch>=2.0
torchvision>=0.15
```

---

### 3.2 Detection

#### `bev/pipeline/detector.py` — `YOLOPv2Detector`

Wraps the YOLOPv2 TorchScript model (`.pt` file). No dependency on the original training framework — loads and runs purely via `torch.jit.load`.

**Forward pass returns:**
- `raw_predictions` — raw bounding box predictions across 3 scales (strides 8, 16, 32)
- `drivable_area_mask` — binary segmentation of drivable area (road)
- `lane_line_mask` — binary segmentation of lane markings

**Details:**
- Multi-scale decoding: combines outputs from 3 YOLO heads
- Segmentation outputs are bilinearly upsampled back to original frame resolution
- A warm-up forward pass runs during `__init__` to pre-compile the JIT graph

---

### 3.3 Geometry & BEV Transformation

#### `bev/pipeline/geometry.py` — `compute_bev_homography()`

Computes the 3×3 perspective transform (homography) mapping the image plane to a canonical Bird's Eye View canvas. Called once per video on the first frame that has a clean drivable-area mask.

**Algorithm — Mask-Based Planar Homography:**
1. Threshold the drivable-area mask to binary
2. **Bottom band** (lower 10% of road region): find leftmost and rightmost non-zero pixels → two source points
3. **Top band** (top 15% of road region): find leftmost and rightmost non-zero pixels → two more source points
4. Map these 4 source points to 4 corresponding destination points on the BEV canvas
5. Call `cv2.getPerspectiveTransform` (Direct Linear Transform — DLT)

**Scale factor:**

$$s = \frac{W_{road}}{0.6 \times W_{canvas}} \quad \text{(metres per pixel)}$$

where $W_{road}$ is `road_width_m` (default 7.0 m) and 0.6 is the fraction of canvas width occupied by the road.

**Returns:** `(H: 3×3 ndarray, scale_factor: float)` or `(None, None)` if the mask is too sparse.

---

#### `bev/docs/bev-transformation-survey.md` — BEV Method Comparison

Comprehensive (~600-line) technical analysis comparing 5 approaches to BEV transformation:

| Method | Reprojection Error at 20 m | Requires |
|--------|---------------------------|----------|
| **Current (mask-based homography)** | 0.5–2.0 m | Drivable-area segmentation |
| Calibrated IPM | 0.1–0.5 m | Camera intrinsics + extrinsics |
| IPM + Monocular Depth | 0.2–0.8 m | Depth model (GPU) |
| LSS / BEVFusion | 0.2–0.5 m | Training data, GPU |
| Learned Homography Networks | 0.3–1.0 m | Training data, GPU |

**Conclusion:** The current mask-based approach is justified for a CPU-only constraint. Calibrated IPM is a zero-cost upgrade if camera intrinsics are available.

---

### 3.4 Tracking

#### `bev/pipeline/tracker.py` — SORT Tracker

Implements the **SORT (Simple Online and Realtime Tracking)** algorithm.

**Classes:**

- `Sort` — Multi-object tracker managing a pool of `_KalmanBoxTracker` instances
- `_KalmanBoxTracker` — Single-object tracker using a constant-velocity Kalman filter

**State vector (7-D):** `[cx, cy, aspect_ratio, scale, vx, vy, scale_rate]` in image space

**Matching:** IoU-based Hungarian assignment. Uses `lap` solver if available, falls back to `scipy.optimize.linear_sum_assignment`.

**Output:** `(M, 5)` array of `[x1, y1, x2, y2, track_id]` for currently confirmed tracks.

**Key parameters:**
- `max_age = 1` — frames before unmatched track is deleted
- `min_hits = 3` — detections before a track is reported as confirmed
- `iou_threshold = 0.3` — minimum IoU for matching

---

### 3.5 Speed Estimation

#### `bev/speed/calibration.py` — `BevMetricCalibration`

Converts BEV pixel coordinates to physical metric coordinates (metres) and back.

- **Origin:** Bottom-centre of the BEV canvas (the point nearest to the camera)
- **Scaling:** Isotropic — same m/px ratio for both axes
- **Methods:** `px_to_m(x_px, y_px)`, `m_to_px(x_m, y_m)`

---

#### `bev/speed/kalman_ca.py` — `CAKalmanFilter`

A **Constant Acceleration (CA) Kalman filter** with 6-state vector `[px, py, vx, vy, ax, ay]`.

**State-transition matrix $F(\Delta t)$** encodes full kinematic equations:

$$p(t+\Delta t) = p(t) + v(t)\Delta t + \frac{1}{2}a(t)\Delta t^2$$

$$v(t+\Delta t) = v(t) + a(t)\Delta t$$

**Observation matrix $H$:** Observes position only; velocity and acceleration are latent.

**Covariance update:** Joseph-form $P = (I - KH)P(I - KH)^T + KRK^T$ — numerically stable and guaranteed positive-semidefinite.

**Exposed properties:** `velocity_mps`, `speed_kmh`, `heading_deg`, `position_m`

**Noise parameters:**
- Process noise (acceleration): $\sigma_a = 2.0\ \text{m/s}^2$
- Observation noise (BEV position): $\sigma_{obs} = 1.5\ \text{m}$

---

#### `bev/speed/estimator.py` — `SpeedEstimator`

Manages a dictionary of per-track `CAKalmanFilter` instances. On each frame:

1. Convert BEV pixel position to metres via `BevMetricCalibration`
2. Create new filter for new track IDs; update existing filters
3. Run predict → update Kalman cycle
4. Extract raw speed, apply EMA smoothing:

$$s_t = \alpha \cdot s_{raw} + (1-\alpha) \cdot s_{t-1}, \quad \alpha = 0.35$$

5. Auto-delete tracks absent for more than `_STALE_TTL = 5` frames
6. Return `{track_id: speed_kmh}` dict

The EMA with $\alpha = 0.35$ gives an effective window of ~3 frames (66 ms at 30 fps), suppressing spikes from track re-association events.

---

#### `bev/docs/speed-estimation-theory.md` — Speed Estimation Theory

~400-line document covering:
- The full coordinate frame system (image pixels → BEV pixels → metric ground plane)
- PCWNA (Piecewise Constant White Noise Acceleration) noise model derivation
- Justification for $\sigma_a = 2.0\ \text{m/s}^2$ (urban vehicle max ~4 m/s² acceleration)
- EMA window selection rationale
- Expected accuracy bounds

---

### 3.6 Output & Visualization

#### `bev/pipeline/output.py` — `TrackState` & `build_track_states()`

`TrackState` is the central structured data object for one tracked vehicle at one frame:

| Field | Type | Description |
|-------|------|-------------|
| `track_id` | int | SORT track identifier |
| `frame` | int | Frame index |
| `bev_x`, `bev_y` | float | BEV canvas position (pixels) |
| `x_m`, `y_m` | float | Ground-plane position (metres) |
| `vx_mps`, `vy_mps` | float | Velocity vector (m/s) |
| `speed_kmh` | float | Scalar speed (km/h) |
| `near_miss` | Optional | `NearMissResult` dataclass |

`to_dict()` serializes to JSON-safe dict with near-miss fields inlined: `risk_level`, `ponm`, `conflict`, `ttc`, `is_near_miss`.

`build_track_states()` assembles the list from BEV projections, calibration, speed estimator, and optional near-miss results.

---

#### `bev/pipeline/visualizer.py` — BEV Rendering (~450 lines)

Collection of stateless rendering functions operating on NumPy arrays:

| Function | Purpose |
|----------|---------|
| `track_color(track_id)` | Stable MD5-based colour per track ID (consistent across frames) |
| `build_seg_overlay()` | Blend drivable-area (green) and lane-lines (red) onto frame |
| `project_lane_lines()` | Fit cubic polynomials to lane components, warp to BEV canvas |
| `project_vehicles()` | Project vehicle centre points through homography to BEV canvas |
| `_speed_color()` | Green (0–40 km/h) → yellow (40–80) → red (80+) |
| `render_bev()` | Compose full BEV canvas with vehicles, lanes, speed labels, velocity arrows, risk rings |
| `stitch()` | Horizontal concatenation of front-camera and BEV views |

**Risk overlay:** When `risk_level ≥ WARNING`, a coloured ring is drawn around the vehicle with PoNM and TTC annotations.

---

#### `bev/visualize_tracks.py` — Standalone JSONL Renderer

A standalone script that reads saved `.tracks.jsonl` files and produces a simulator-style dashboard video. Does not require the BEV pipeline at runtime — operates purely from saved JSONL data.

- Infers global coordinate ranges from all track positions
- Left panel: BEV scene (ego vehicle + tracked objects + velocity arrows + risk highlighting)
- Right panel: nearest-object properties + per-object table

---

#### `bev/pipeline/jsonl_visualizer.py` — Dashboard Renderer (~250 lines)

`render_dashboard_frame(record)` produces a single dashboard frame from one JSONL record:

- **Left panel:** BEV scene with road/lane grid, ego vehicle (white), tracked objects (colour-coded by risk), velocity arrows
- **Right panel (420 px):** SIM-STYLE header, frame counter, nearest object properties, per-object data table
- **Risk colour scheme:** SAFE (green) → WARNING (yellow) → NEAR_MISS (orange) → COLLISION (red)
- `estimate_ego_state()` infers ego velocity from the median of all object velocities (useful for dashcam scenes where ego is not tracked)

---

### 3.7 Media Loader

#### `bev/media/loader.py` — `LoadImages`

Iterator class that abstracts over images, videos, directories, and glob patterns.

- Constructor accepts: single file path, directory, or glob pattern
- Lazy iteration: `__iter__` / `__next__` protocol (no preloading)
- Resizes frames to canonical **1280×720**, then letterboxes to model `img_size`
- Returns tuple per frame: `(path, img_chw_float32, im0_hwc_uint8, cv2.VideoCapture)`
- Supported image formats: `.jpg`, `.png`, `.bmp`, `.tif`, `.webp`, etc.
- Supported video formats: `.mp4`, `.avi`, `.mov`, `.mkv`, etc.

---

### 3.8 Utilities

#### `bev/utils/nms.py` — Detection Post-processing (~200 lines)

| Function | Description |
|----------|-------------|
| `non_max_suppression(pred, conf_thres, iou_thres)` | Filters raw `(batch, N, 85)` predictions; returns list of `(M, 6)` per image |
| `xywh2xyxy(x)` | Convert `[cx, cy, w, h]` → `[x1, y1, x2, y2]` |
| `xyxy2xywh(x)` | Reverse conversion |
| `scale_coords(img_shape, coords, original_shape)` | Rescale from letterboxed inference space back to original frame |
| `box_iou(boxes1, boxes2)` | Pairwise IoU computation (vectorised) |

---

### 3.9 Near-Miss Adapter

#### `bev/nearmiss/adapter.py` — `NearMissAdapter`

Thin wrapper that connects the BEV pipeline to the Simulator's stochastic predictor.

- `update(track_states, ego_speed_mps)` → `{track_id: NearMissResult}`
- Internally calls `bridge.track_states_to_frame()` to convert coordinate frames, then invokes `StochasticPredictor`

`NearMissResult` dataclass fields:

| Field | Type | Description |
|-------|------|-------------|
| `track_id` | int | |
| `risk_level` | `RiskLevel` | SAFE / WARNING / NEAR_MISS / COLLISION |
| `ponm` | float | Probability of Near-Miss (0–1) |
| `conflict_type` | str | e.g. `"REAR_END"` |
| `ttc` | Optional[float] | Time to Collision (s) |
| `drac` | Optional[float] | Deceleration Rate to Avoid Collision |
| `is_near_miss` | bool | `ponm > 0.4` |
| `warning_message` | str | Human-readable warning |

---

#### `bev/nearmiss/bridge.py` — Coordinate Frame Mapping (~120 lines)

`track_states_to_frame(track_states, ego_speed_mps)` converts a list of `TrackState` (BEV metric frame) to a `FrameData` object (Simulator ego-centric frame).

**Coordinate transformation:**

| BEV Metric Frame | Simulator Ego-Centric Frame |
|------------------|-----------------------------|
| $+x$ = RIGHT (lateral) | $+x$ = FORWARD (longitudinal) |
| $+y$ = FORWARD (depth) | $+y$ = LEFT (lateral) |

$$x_{sim} = y_{bev}, \quad y_{sim} = -x_{bev}$$
$$v_{x,sim} = v_{y,bev} - v_{y,ego}, \quad v_{y,sim} = -v_{x,bev}$$

Default object dimensions are looked up from a class table (car: 4.5×1.8 m, truck: 12×2.5 m, motorcycle: 2.2×0.8 m, etc.).

---

### 3.10 Tests

#### `bev/tests/test_smoke.py` — Unit Tests (~200 lines)

Smoke tests that use only synthetic data — no GPU or model weights required.

| Test Class | What It Tests |
|------------|---------------|
| `TestNMS` | Output shape and confidence filtering of `non_max_suppression` |
| `TestGeometry` | That `compute_bev_homography` returns a valid 3×3 matrix |
| `TestSort` | SORT tracker output shape and track ID consistency |
| `TestVisualizer` | Segmentation overlay shape and dtype |

---

### 3.11 BEV Documentation

#### `bev/README.md`

Project overview covering:
- What the pipeline does vs. the original demo
- Stage-by-stage comparison table (original vs. reimplemented)
- Output format description (`.tracks.jsonl` schema)
- BEV overlay legend (track ID, speed, position, velocity, risk ring)
- Quick-start commands
- Key differences from original: no TensorFlow, no CNN-based geometry

---

## 4. Simulator (`Simulator/`)

### 4.1 Entry Points

#### `Simulator/main.py` — Unified Entry Point (~150 lines)

Supports both CLI and GUI modes:

| Mode | Flag | Action |
|------|------|--------|
| Generate data | `--generate` | Call `SyntheticDataGenerator` |
| Run prediction | `--input <csv>` | Load CSV, run selected algorithm |
| Evaluate | `--evaluate` | Compare predictions vs. ground truth |
| Visualize | `--visualize` | Render BEV dashboard |
| GUI (default) | *(no flag)* | Launch `gui_app.py` Tkinter interface |

---

#### `Simulator/demo.py` — Standalone Demonstration (~300 lines)

Self-contained script demonstrating the full offline pipeline:

1. Generate 20 synthetic scenarios (seed=42 for reproducibility)
2. Export to CSV + metadata JSON
3. Re-import from CSV
4. Run both `NearMissPredictor` (deterministic) and `StochasticPredictor` (Monte Carlo)
5. Compute SSM metrics, print example predictions, evaluate performance

---

#### `Simulator/gui_app.py` — Tkinter GUI

Interactive GUI allowing the user to:
- Configure scenario generation parameters
- Select prediction algorithm from the registry
- Visualise the BEV scene and risk dashboard
- Export results

---

#### `Simulator/requirements.txt`

```
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
pillow>=8.0.0
scipy>=1.7.0   # optional
```

---

### 4.2 Algorithm Framework

#### `Simulator/Algorithm/base_algorithm.py` — Abstract Interface (~60 lines)

`NearMissAlgorithm(ABC)` defines the interface all prediction algorithms must implement:

```python
@abstractmethod
def predict_scenario(self, scenario_id: str, frames: List[FrameData]) -> ScenarioPrediction:
    ...
```

`ScenarioPrediction` dataclass:

| Field | Description |
|-------|-------------|
| `scenario_id` | Scenario identifier |
| `predictions` | List of per-frame `PredictionResult` |
| `near_miss_detected` | Boolean: any frame had near-miss? |
| `max_risk_level` | Highest `RiskLevel` seen |
| `max_confidence` | Highest confidence (PoNM for stochastic, rule-score for deterministic) |
| `summary` | Human-readable string |

`predict_dataset()` is a convenience method that applies `predict_scenario` across all scenarios in a dataset dict.

---

#### `Simulator/Algorithm/registry.py` — Plugin Registration (~35 lines)

`AlgorithmRegistry` maps algorithm names to classes. Algorithms register themselves via a decorator:

```python
@AlgorithmRegistry.register
class MyAlgorithm(NearMissAlgorithm):
    ...
```

The GUI calls `AlgorithmRegistry.list_algorithms()` to dynamically populate the algorithm selector dropdown.

---

### 4.3 SSM Calculator

#### `Simulator/Algorithm/ssm_calculator.py` — `SSMCalculator` (~350 lines)

Computes the four standard **Surrogate Safety Measures (SSMs)** for a single object relative to the ego vehicle.

**TTC (Time to Collision):**
$$TTC = \frac{x_{rel}}{v_{rel}}$$
Valid only when the object is ahead (`x_rel > 0`) and approaching (`v_{rel} < 0`). A 2D quadratic variant solves the trajectory intersection equation for lateral conflicts.

**DRAC (Deceleration Rate to Avoid Collision):**
$$DRAC = \frac{v_{rel}^2}{2 \cdot d_{longitudinal}}$$

**PET (Post-Encroachment Time):** Time difference between when ego and object occupy the same spatial point.

**MDR (Minimum Distance Ratio):**
$$MDR = \frac{d_{actual}}{d_{safe}}, \quad d_{safe} = v \cdot t_{reaction} + d_{min}$$

Output: `SSMResult(ttc, drac, pet, mdr, distance, relative_velocity, risk_level)`

**Note:** All distance calculations are centre-to-centre; object physical dimensions are not currently subtracted.

---

#### Default SSM Thresholds (`Simulator/Utils/config.py`):

| SSM | SAFE | WARNING | NEAR_MISS | COLLISION |
|-----|------|---------|-----------|-----------|
| TTC (s) | > 4.0 | 1.0–4.0 | 0.5–1.0 | < 0.5 |
| DRAC (m/s²) | < 2.0 | 2.0–4.0 | 4.0–6.0 | > 6.0 |
| MDR | > 1.5 | 1.0–1.5 | 0.5–1.0 | < 0.5 |

---

### 4.4 Trajectory Models

#### `Simulator/Algorithm/trajectory_model.py` — `TrajectoryModel` (~250 lines)

Three trajectory prediction models, all implementing `predict(obj, horizon) → List[PredictedState]`:

| Model | Equation | Use Case |
|-------|----------|----------|
| **CV (Constant Velocity)** | $x(t) = x_0 + v_x t$ | Default; most common |
| **CA (Constant Acceleration)** | $x(t) = x_0 + v_x t + \frac{1}{2}a_x t^2$ | Braking/acceleration events |
| **CTRV (Const. Turn Rate & Velocity)** | Curved motion model | Lane changes, intersections |

Uncertainty grows as: $\sigma(t) = \sigma_0 \sqrt{t}$ (standard for CV models).

`PredictedState`: position, velocity, heading, `uncertainty_x`, `uncertainty_y`

---

### 4.5 Deterministic Predictor

#### `Simulator/Algorithm/near_miss_predictor.py` — `NearMissPredictor` (~450 lines)

Rule-based algorithm using SSMs + geometric conflict detection.

**Conflict Type Detection (5 patterns):**

| Conflict | Geometric Condition |
|----------|-------------------|
| `REAR_END` | Object ahead, same lane ($\|v_y\| < 1.0$ m/s), approaching ($v_x < -1.0$ m/s) |
| `LANE_CHANGE` | Adjacent lane, $\|v_y\| < 2.5$ m/s, converging laterally, $v_x < -3.0$ m/s |
| `CUTOFF` | $0 < dx < 40$ m, $0 < \|dy\| < 7$ m, approaching |
| `BROADSIDE` | $\|v_y\| > 4.0$ m/s, different lane, $-10 < dx < 45$ m |
| `RIGHT_OF_WAY` | $0 < dx < 60$ m, $\|dy\| > 5.25$ m, converging laterally |

**Near-miss classification (True if ANY of):**
1. Risk level ≥ NEAR_MISS from SSMs alone
2. ≥ 2 SSM criteria breached simultaneously
3. ≥ 1 SSM criteria + a conflict type detected

**Confidence scoring (base 0.5):**
- +0.1 per 5-frame history bracket (rewards temporal consistency)
- +0.2 if 2 SSMs agree; +0.1 if 3 SSMs agree
- +0.1 if a conflict type was detected

Per-track 30-frame rolling history enables temporal consistency checks.

---

### 4.6 Stochastic Predictor

#### `Simulator/Algorithm/stochastic_predictor.py` — `StochasticPredictor` (~300 lines)

The **novel contribution** of the research. Produces a **Probability of Near-Miss (PoNM)** rather than a binary classification.

**Algorithm:**

1. For each object, sample $N$ perturbed states:
   $$x_{sample} \sim \mathcal{N}(x_{mean}, \sigma_{pos}), \quad v_{sample} \sim \mathcal{N}(v_{mean}, \sigma_{vel})$$

2. For each sample, calculate SSMs and check against thresholds

3. Aggregate:
   $$PoNM = \frac{\text{number of samples classified as near-miss}}{N}$$

4. Map PoNM to risk level:

| PoNM Range | Risk Level |
|------------|------------|
| 0.0 – 0.1 | SAFE |
| 0.1 – 0.4 | WARNING |
| 0.4 – 0.8 | NEAR_MISS |
| > 0.8 | COLLISION |

**Uncertainty parameters:**
- Position: $\sigma_{pos} = 0.5\ \text{m}$
- Velocity: $\sigma_{vel} = 1.0\ \text{m/s}$
- Acceleration: $\sigma_{acc} = 2.0\ \text{m/s}^2$

**Default samples:** $N = 200$ (configurable via `--nearmiss-samples` in the BEV pipeline)

Conflict type detection logic is identical to the deterministic predictor.

---

### 4.7 Data Layer

#### `Simulator/Sources/scenario_types.py` — Core Data Model (~200 lines)

All dataclasses and enums used throughout the Simulator:

**Core dataclasses:**

| Class | Key Fields |
|-------|-----------|
| `TrackedObject` | `object_id`, `x`, `y`, `vx`, `vy`, `length`, `width`, `object_class`, `heading`, `role` |
| `EgoVehicle` | position always (0,0); `vx`, `vy`, dimensions |
| `FrameData` | `frame_id`, `timestamp`, `ego`, `objects[]`, `ground_truth_events[]` |
| `ScenarioConfig` | Parameters for synthetic scenario generation |

**Enums:**
- `ScenarioType`: 15 variants (5 near-miss + 5 safe + 5 collision), only `MIXED_NEAR_MISS` used in generation
- `ObjectRole`: `lead`, `adjacent`, `crossing`, `pedestrian`, `background`
- `RiskLevel`: `SAFE(0)` → `WARNING(1)` → `NEAR_MISS(2)` → `COLLISION(3)`

---

#### `Simulator/Utils/config.py` — System Configuration (~200 lines)

| Config Class | Purpose |
|--------------|---------|
| `SSMThresholds` | TTC/DRAC/PET/MDR thresholds per risk level |
| `SimulationConfig` | dt=0.1s, duration=10s, ego_velocity=15 m/s, lane_width=3.5m, horizon=3s |
| `ObjectDimensions` | Car (4.5×1.8m), Truck (12×2.5m), Motorcycle (2.2×0.8m), etc. |

---

### 4.8 Evaluation

#### `Simulator/collect_metrics.py` — Quick Metrics (~30 lines)

Loads the last 2–3 evaluation JSON files from `Results/` and prints a summary:
- Confusion matrix (TP/TN/FP/FN)
- Accuracy, precision, recall, F1, FPR
- Type accuracy (conflict type classification)
- Brier score, AUROC, mean t-IoU

---

#### `Simulator/check_types.py` — Conflict Type Analysis (~25 lines)

Analyses `type_confusion` entries from evaluation results and prints per-type mismatch distributions (e.g., "REAR_END classified as LANE_CHANGE: 3 times").

---

#### `Simulator/Results/`

Pre-computed evaluation results from multiple runs stored as paired `.json` (machine-readable) + `.txt` (human-readable) files. File naming format: `evaluation_YYYYMMDD_HHMMSS.*`.

---

### 4.9 Simulator Documentation

#### `Simulator/README.md`

Covers:
- Feature list (data generation, scenario editor, algorithm registry, BEV visualisation, evaluation)
- Risk level definitions
- 5 conflict type descriptions
- Algorithm plugin system usage
- Quick-start guide

---

#### `Simulator/Documentations/project_knowledge_summary.md` (~350 lines)

Detailed architecture reference:
- High-level system diagram
- Complete data model field tables
- SSM formulas with parameter tables
- Threshold tables (TTC/DRAC/PET/MDR by risk level)
- Trajectory model descriptions
- Algorithm interface specification
- Rule-based predictor logic walkthrough

---

#### `Simulator/docs/` — Research Paper Sections

The `docs/` subfolder contains the actual research paper being written, section by section:

| File | Content |
|------|---------|
| `abstract.md` | Paper abstract |
| `section1_introduction.md` | Introduction & motivation |
| `section2_related_works.md` | Literature review (2021–2026) |
| `section3_methodology.md` | System methodology |
| `section4_results.md` | Experimental results |
| `section4_tables.txt` | Result tables (raw) |
| `section5_discussion.md` | Analysis & discussion |
| `section6_conclusion.md` | Conclusion & future work |
| `evaluation_theory_plan.md` | Evaluation design |
| `near_miss_explanation.md` | Near-miss concept background |
| `references_sec1_sec3_ieee.md` | IEEE-formatted references |
| `references_sec1_sec3.ris` | RIS export of references |
| `related_research_2021_2026.md` | Survey of related work |
| `research_paper_structure.md` | Paper outline |
| `fig2_caption.md` | Figure caption |

---

#### `Simulator/experiments/robustness_study.py`

Script for running robustness experiments (varying noise levels, prediction horizons, etc.) to support the paper's results section.

---

## 5. Top-Level Documentation (`docs/`)

#### `docs/source-code-demo.md` (~400 lines)

Analysis of the `previous/Source Code - Demo` codebase. Describes:
- Original 3-task pipeline: YOLOPv2 detection + TensorFlow CNN camera geometry + OpenCV perspective transform
- Mixed PyTorch + TensorFlow v1 architecture
- Hard-coded matplotlib TkAgg backend issue
- Incomplete VGG-16 checkpoint discovery
- Guidance on what the YOLO26 upgrade would require (not a drop-in replacement; must train 3 output heads: detection + drivable-area + lane-line)

---

#### `docs/yolo26-training-strategy.md` (~150 lines)

Migration guide from YOLOPv2 to YOLO26:
- **Goal:** YOLO26 parity with original multi-task output (detection + 2 segmentation heads)
- **Recommended path:** Train segmentation branch first → keep geometry separate → fold in later
- **Real-time targets:** ≥25 FPS (playable), 15–25 FPS (near-real-time), <15 FPS (accuracy-first)
- **Latency budget breakdown:** decode → resize → inference → post-processing → homography → BEV warp → render

---

## 6. Previous Work (`previous/`)

#### `previous/Source Code - Demo/`

Historical codebase from the original demo project. Reference only — not used at runtime.

| File/Folder | Contents |
|-------------|----------|
| `demo.py` | Original main entry point |
| `utils/utils.py` | YOLOPv2 helpers + original SORT implementation |
| `data/weights/yolopv2.pt` | TorchScript model weights |
| `data/weights/` | CNN checkpoints: `inception-v4`, `vgg-16` (geometry estimation) |
| `test/example6.png` | Sample test image |
| `test/01104.mp4` | Sample test video |

---

#### `previous/TA_Repo/`

Related thesis repository by **Akmal Nafis**, titled *"Estimasi Kecepatan Relatif dengan Penghapusan Objek Di Optical Flow"* (Relative Speed Estimation with Object Removal from Optical Flow).

- **Approach:** RAFT optical flow + Sernet-former segmentation (alternative to BEV homography)
- **Key idea:** Subtract object optical flow from scene flow to isolate ego-motion; estimate relative speed from flow magnitude
- **Structure:** `extracted_frames/`, `flow/`, `flow_diff/`, `training_classification/`, `training_regression/`
- **Status:** Reference material only; the BEV pipeline takes a different approach

---

## 7. Full Data Flow

### BEV Pipeline (Online / Real-Time)

```
[Video/Image File]
        │
        ▼
  media.loader.LoadImages
  (resize → 1280×720, letterbox → img_size)
        │
        ▼
  pipeline.detector.YOLOPv2Detector
  → raw_predictions, drivable_area_mask, lane_line_mask
        │
        ├──────────────────────────────────────────┐
        ▼                                          ▼
  utils.nms.non_max_suppression           pipeline.geometry.compute_bev_homography
  → filtered [x1,y1,x2,y2,conf,cls]       → H (3×3 matrix), scale_factor
        │                                          │
        ▼                                          │
  pipeline.tracker.Sort                            │
  → [x1,y1,x2,y2,track_id]                       │
        │                                          │
        ▼                                          │
  pipeline.visualizer.project_vehicles ◄───────────┘
  → BEV pixel positions per track_id
        │
        ▼
  speed.calibration.BevMetricCalibration
  → metric positions (metres)
        │
        ▼
  speed.estimator.SpeedEstimator
    → speed.kalman_ca.CAKalmanFilter (one per track)
  → {track_id: speed_kmh, vx_mps, vy_mps}
        │
        ▼
  nearmiss.adapter.NearMissAdapter
    → nearmiss.bridge.track_states_to_frame (coordinate transform)
    → Simulator.Algorithm.StochasticPredictor (Monte Carlo SSM)
  → {track_id: NearMissResult}
        │
        ▼
  pipeline.output.build_track_states
  → List[TrackState]
        │
        ├────────────────────────────────┐
        ▼                                ▼
  pipeline.visualizer.render_bev    .tracks.jsonl
  + stitch (front + BEV)           (line-delimited JSON)
  → display / video output
```

---

### Simulator (Offline / Evaluation)

```
Simulator/main.py or demo.py
        │
        ├── Sources.SyntheticDataGenerator
        │   → Dict[scenario_id → List[FrameData]]
        │
        ├── Sources.DataLoader.export_to_csv()
        │   → Dataset/*.csv + *_metadata.json
        │
        ├── Sources.DataLoader.import_from_csv()
        │   ← Dataset/*.csv
        │
        ├── Algorithm.NearMissPredictor.predict_dataset()      (deterministic)
        │   → Dict[scenario_id → ScenarioPrediction]
        │
        ├── Algorithm.StochasticPredictor.predict_dataset()    (stochastic)
        │   → Dict[scenario_id → ScenarioPrediction]
        │
        └── Utils.Evaluator
            → Results/evaluation_*.json + .txt
```

---

## 8. Key Technical Concepts

### 8.1 Coordinate Frames

Three coordinate frames are in use across the system:

| Frame | Origin | +x | +y | Units |
|-------|--------|----|----|-------|
| **Image** | Top-left | Right | Down | Pixels |
| **BEV Canvas** | Top-left | Right | Down | Pixels |
| **BEV Metric** | Bottom-centre of canvas | Right (lateral) | Forward (depth) | Metres |
| **Simulator Ego-Centric** | Ego vehicle centre | Forward (longitudinal) | Left (lateral) | Metres |

The bridge in `bev/nearmiss/bridge.py` handles the critical transformation between BEV Metric and Simulator Ego-Centric frames.

---

### 8.2 Novel Contribution: Stochastic Near-Miss Prediction

The key research contribution is replacing binary near-miss classification with a **Probability of Near-Miss (PoNM)**:

$$PoNM = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}[\text{sample}_i \text{ is a near-miss}]$$

This allows the system to express uncertainty naturally (e.g., PoNM=0.6 means "60% of plausible trajectories lead to a near-miss") rather than committing to a binary label.

---

### 8.3 Speed Estimation Accuracy Bounds

Given:
- BEV reprojection error: 0.5–2.0 m at 20 m depth
- Scale calibration error: depends on road-width accuracy
- CA-Kalman filter: smooths noise but cannot correct systematic bias

Expected speed accuracy: ±5–10 km/h for vehicles at 10–30 m range.

---

### 8.4 YOLOPv2 Multi-Task Output

YOLOPv2 produces three outputs simultaneously from a shared backbone:
1. **Detection head** — bounding boxes + objectness + class scores (YOLO format)
2. **Drivable area segmentation head** — binary mask of road surface
3. **Lane line segmentation head** — binary mask of lane markings

The BEV pipeline uses all three: detection → SORT tracker; drivable area → BEV homography; lane lines → BEV visualisation.

---

## 9. File Reference Table

| Path | Purpose | Key Contents |
|------|---------|-------------|
| `bev/run.py` | Main CLI entry point | Pipeline orchestration, CLI args |
| `bev/requirements.txt` | BEV dependencies | filterpy, lap, torch, opencv |
| `bev/pipeline/config.py` | Configuration | `PipelineConfig` dataclass |
| `bev/pipeline/detector.py` | YOLOPv2 wrapper | `YOLOPv2Detector` class |
| `bev/pipeline/geometry.py` | BEV homography | `compute_bev_homography()` |
| `bev/pipeline/tracker.py` | SORT tracker | `Sort`, `_KalmanBoxTracker` |
| `bev/pipeline/output.py` | Structured output | `TrackState`, `build_track_states()` |
| `bev/pipeline/visualizer.py` | BEV rendering | `render_bev()`, `stitch()`, `track_color()` |
| `bev/pipeline/jsonl_visualizer.py` | Dashboard rendering | `render_dashboard_frame()` |
| `bev/speed/calibration.py` | Pixel↔metre | `BevMetricCalibration` |
| `bev/speed/kalman_ca.py` | CA-Kalman filter | `CAKalmanFilter` (6-state) |
| `bev/speed/estimator.py` | Per-track speed | `SpeedEstimator` + EMA |
| `bev/media/loader.py` | Frame iterator | `LoadImages` |
| `bev/utils/nms.py` | Detection filtering | `non_max_suppression()`, `box_iou()` |
| `bev/nearmiss/adapter.py` | Near-miss bridge | `NearMissAdapter`, `NearMissResult` |
| `bev/nearmiss/bridge.py` | Coord transform | `track_states_to_frame()` |
| `bev/visualize_tracks.py` | JSONL renderer | Standalone dashboard video |
| `bev/tests/test_smoke.py` | Unit tests | Smoke tests (no GPU needed) |
| `bev/README.md` | BEV overview | Quick start, output format |
| `bev/docs/bev-transformation-survey.md` | BEV theory | 5-method comparison, error tables |
| `bev/docs/speed-estimation-theory.md` | Speed theory | Kalman model, noise derivation |
| `Simulator/main.py` | Sim entry point | CLI/GUI modes |
| `Simulator/demo.py` | Demo script | End-to-end offline demo |
| `Simulator/gui_app.py` | Tkinter GUI | Interactive scenario editor |
| `Simulator/collect_metrics.py` | Metrics summary | Confusion matrix, F1, AUROC |
| `Simulator/check_types.py` | Type accuracy | Conflict type confusion |
| `Simulator/Algorithm/base_algorithm.py` | Abstract interface | `NearMissAlgorithm(ABC)` |
| `Simulator/Algorithm/registry.py` | Plugin system | `AlgorithmRegistry` |
| `Simulator/Algorithm/ssm_calculator.py` | SSM metrics | TTC, DRAC, PET, MDR |
| `Simulator/Algorithm/trajectory_model.py` | Trajectory prediction | CV, CA, CTRV models |
| `Simulator/Algorithm/near_miss_predictor.py` | Deterministic | Rule-based SSM predictor |
| `Simulator/Algorithm/stochastic_predictor.py` | **Novel: Stochastic** | Monte Carlo PoNM |
| `Simulator/Algorithm/baseline_predictor.py` | Baseline | Simple threshold predictor |
| `Simulator/Documentations/project_knowledge_summary.md` | Architecture ref | Complete system reference |
| `Simulator/docs/` | Research paper | All 6 paper sections |
| `Simulator/Dataset/` | Evaluation data | Synthetic CSVs + metadata |
| `Simulator/Results/` | Eval results | JSON + TXT evaluation reports |
| `Simulator/requirements.txt` | Sim dependencies | numpy, pandas, matplotlib |
| `Simulator/README.md` | Sim overview | Feature list, quick start |
| `docs/source-code-demo.md` | Original demo analysis | Architecture, findings |
| `docs/yolo26-training-strategy.md` | YOLO26 migration | Training strategy, FPS targets |
| `previous/Source Code - Demo/demo.py` | Original demo | Historical reference code |
| `previous/Source Code - Demo/utils/utils.py` | Original utils | YOLOPv2 helpers, original SORT |
| `previous/TA_Repo/readme.md` | Related thesis | Optical flow speed estimation |

---

*This document was auto-generated by GitHub Copilot on 2026-05-09.*
