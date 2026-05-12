# BEV - Bird's-Eye-View Road Scene Pipeline

A structured, TensorFlow-free recreation of the original
previous/Source Code - Demo pipeline, extended with:

- metric speed estimation (vx, vy, speed)
- per-track structured output for downstream algorithms
- stochastic near-miss prediction (Monte Carlo SSM)
- BEV risk overlays (PoNM, conflict type, TTC)

## What it does

| Stage | Original | This version |
|---|---|---|
| Detection + segmentation | YOLOPv2 TorchScript | YOLOPv2 TorchScript (unchanged) |
| Camera geometry | TF v1 Inception-v4 / VGG-16 CNN | Classical mask-based homography (pure NumPy + OpenCV) |
| Tracking | SORT (embedded in utils.py) | SORT (`pipeline/tracker.py`) |
| Speed estimation | Not available | CA-Kalman + EMA smoothing (`speed/`) |
| Near-miss risk | Not available | Stochastic Monte Carlo SSM (`nearmiss/`) |
| BEV render | Scattered in `demo.py` | `pipeline/visualizer.py` |

The output is a side-by-side result:

- left: annotated front-camera view
- right: top-down BEV canvas with tracks, speed, velocity vector, and risk overlay

## Project layout

```
bev/
├── run.py                  # CLI entry point
├── requirements.txt
├── speed/
│   ├── calibration.py      # pixel <-> metric conversion
│   ├── kalman_ca.py        # constant-acceleration Kalman filter
│   └── estimator.py        # multi-track speed estimation
├── nearmiss/
│   ├── __init__.py
│   ├── bridge.py           # BEV TrackState -> Simulator frame mapping
│   └── adapter.py          # online stochastic near-miss predictor wrapper
├── pipeline/
│   ├── config.py           # PipelineConfig dataclass (all knobs in one place)
│   ├── detector.py         # YOLOPv2Detector — model I/O
│   ├── geometry.py         # compute_bev_homography — mask → perspective transform
│   ├── tracker.py          # Sort — Kalman multi-object tracker
│   ├── output.py           # TrackState schema + builder
│   └── visualizer.py       # rendering helpers + stitch
├── media/
│   └── loader.py           # LoadImages — image / video iterator
├── utils/
│   └── nms.py              # non_max_suppression, scale_coords, box helpers
├── docs/
│   ├── speed-estimation-theory.md
│   └── bev-transformation-survey.md
└── tests/
    └── test_smoke.py       # synthetic-data unit tests (no GPU / weights needed)
```

## Quick start

### 1. Install dependencies

```bash
cd bev
pip install -r requirements.txt
```

### 2. Get model weights

By default, run.py looks for:

../previous/Source Code - Demo/data/weights/yolopv2.pt

You can override via --weights.

### 3. Run on a single image

```bash
python run.py --source ../previous/Source\ Code\ -\ Demo/test/example6.png
```

### 4. Run on a video

```bash
python run.py --source ../previous/Source\ Code\ -\ Demo/test/01104.mp4 \
              --conf-thres 0.35 --canvas-width 800 --save-tracks
```

### 5. All options

```
--weights        YOLOPv2 TorchScript model path   [../previous/Source Code - Demo/data/weights/yolopv2.pt]
--source         image / video / directory / glob  [test/example6.png]
--img-size       inference resolution (px)         [640]
--conf-thres     detection confidence threshold    [0.3]
--iou-thres      NMS IoU threshold                 [0.45]
--device         torch device: cpu / 0 / 0,1       [cpu]
--classes        filter by COCO class index
--agnostic-nms   class-agnostic NMS
--nosave         skip saving result files
--canvas-width   BEV canvas width (px)             [640]
--canvas-height  BEV canvas height (px)            [480]
--road-width-m   assumed road width for metric calibration [7.0]
--no-speed       disable speed estimation + speed overlays
--save-tracks    write per-frame TrackState JSONL
--no-nearmiss    disable near-miss prediction
--nearmiss-samples  Monte Carlo samples per object per frame [30]
```

## Track output format (.tracks.jsonl)

When --save-tracks is enabled (video mode), a file is written next to the
result video:

result_<input_name>.tracks.jsonl

Each line:

```json
{
    "frame": 42,
    "tracks": [
        {
            "track_id": 7,
            "frame": 42,
            "bev_x": 401.2,
            "bev_y": 188.5,
            "x_m": 1.43,
            "y_m": 22.80,
            "vx_mps": -0.31,
            "vy_mps": 7.22,
            "speed_kmh": 26.1,
            "risk_level": "WARNING",
            "ponm": 0.41,
            "conflict": "lane_change",
            "ttc": 2.18,
            "is_near_miss": false
        }
    ]
}
```

Notes:

- x_m is lateral (right positive), y_m is forward
- vx_mps, vy_mps are metric velocity components for downstream use
- risk fields are present only when near-miss prediction is enabled and available

## BEV overlays

Per tracked object, BEV visualization includes:

- track id and speed label
- position label: (x_m, y_m) in meters
- velocity label: vx, vy in m/s
- velocity direction arrow
- risk ring + PoNM label + TTC/conflict text when risk > SAFE

## Separate simulator-style JSONL visualization

Use the standalone renderer to create a simulator-like dashboard from
the saved .tracks.jsonl output (separate from the default pipeline
visualization):

```bash
python visualize_tracks.py \
    --tracks ../previous/Source\ Code\ -\ Demo/test/result_01104.tracks.jsonl \
    --output ../previous/Source\ Code\ -\ Demo/test/result_01104.simview.mp4
```

Optional preview while rendering:

```bash
python visualize_tracks.py --tracks <path/to/file.tracks.jsonl> --show
```

The generated view includes:

- BEV scene with road/lane context and ego vehicle marker
- tracked-object rectangles + velocity arrows
- risk-colored highlights and PoNM labels
- right-side info panel with:
    - risk summary
    - conflict summary
    - nearest detected object properties (track id, distance, pose/velocity, risk/conflict)
    - tracked-object properties (risk, PoNM, conflict, TTC, speed)

## Run tests

```bash
cd bev
python -m pytest tests/ -v
```

No GPU or model weights are required for the tests.

## Key differences from the original

### Geometry estimation

The original used a TensorFlow v1 CNN
(Inception-v4 or VGG-16, loaded via `tf_slim`) to predict the horizon
line and vertical vanishing point from a single frame.  That required:

- TensorFlow 2.10 with v1 compatibility mode
- `tf_slim`
- Pre-trained checkpoint files (`data/saved_models/`)

This version derives the perspective transform directly from the
**drivable-area segmentation mask** using `cv2.getPerspectiveTransform`.
The four extreme boundary points of the road region define the source
quadrilateral; they are mapped to a rectangle on the BEV canvas.

The quality is comparable for straight-road scenes and requires no
additional model or checkpoint.

### Speed estimation

For each track ID, the pipeline runs a constant-acceleration Kalman filter
on metric BEV coordinates and reports:

- vx_mps, vy_mps
- speed_kmh (EMA-smoothed)

This reduces frame-to-frame jitter compared with finite-difference speed.

### Near-miss prediction

Near-miss prediction is integrated from Simulator/Algorithm/stochastic_predictor.py
via a lightweight adapter. For each track and frame it computes:

- risk level (SAFE/WARNING/NEAR_MISS/COLLISION)
- PoNM (probability of near miss)
- conflict type (rear_end, lane_change, cutoff, broadside, right_of_way, none)
- TTC/DRAC-derived severity metadata (when available)

The adapter performs coordinate conversion from BEV metric frame to the
Simulator ego-centric frame before stochastic sampling.

### Module structure

| Original | This version |
|---|---|
| `demo.py` — 450-line monolith | `run.py` — thin CLI orchestrator |
| `utils/utils.py` — 900 lines mixing 4 concerns | split into `detector.py`, `geometry.py`, `tracker.py`, `visualizer.py`, `utils/nms.py` |
| Global `opt` accessed inside functions | `PipelineConfig` dataclass passed explicitly |
| TF + TorchScript mixed imports | Pure PyTorch + OpenCV |
