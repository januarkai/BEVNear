# Detailed Execution Plan — Homography Head for YOLO26 Multi-Task BEV Pipeline

> **Status as of 2026-05-11.** Grounded in actual file system, dataset sizes, and existing code.  
> References original design docs: `combined-plan-annotation-multitask-nexar.md`, `annotation-tool-homography-opinion.md`, `multitask-homography-training-opinion.md`, `nexar-collision-homography-opinion.md`.

---

## What Already Exists (Do Not Re-Implement)

| Component | Location | State |
|---|---|---|
| `GeometryHead` (GAP + MLP → 8 floats) | `bev_yolo26/model/multitask_yolo26.py:332` | ✅ Implemented |
| `geometry_loss()` (Huber on quad coords) | `bev_yolo26/utils/losses.py:41` | ✅ Implemented |
| `geometry_loss` metric tracking | `bev_yolo26/utils/trainer.py:101` | ✅ Tracked |
| Multi-phase training framework | `bev_yolo26/src/train.py` → `utils/trainer.py` | ✅ Working |
| `geometry_head` phase in YAML config | `bev_yolo26/config/experiments/yolo26s_multitask.yaml:52` | ✅ Defined, `enabled: false` |
| BDD100K images (train + val) | `bev_yolo26/dataset/public/bdd100k/` | ✅ 70,000 train / 10,000 val |
| BDD100K annotations | `bdd100k/train/annotations/bdd100k_labels_images_train.json` | ✅ Present |
| Nexar collision clips (train) | `bev_yolo26/dataset/public/nexar/train/` | ✅ **1,500 clips** (750 collision / 750 non-collision) |
| Nexar timestamps | `nexar/train.csv` (`time_of_event`, `time_of_alert`) | ✅ 750 clips annotated |
| YOLO26 checkpoint | `bev_yolo26/checkpoint/yolo26s_multitask_track1/joint_finetune.pt` | ✅ Trained (no geometry head) |
| BEV pipeline integration point | `bev/pipeline/geometry.py` → `bev/run.py` | ✅ Ready for swap |

**Key discovery**: The training code already tracks `geometry_loss` and the `geometry_head` phase exists in the YAML config. The entire framework is ready — only data and the annotation tool are missing.

---

## Nexar Dataset Facts (Verified)

```
Train:  1,500 clips (750 collision target=1, 750 non-collision target=0)
Test:   1,344 clips (unlabeled — Kaggle format)
Format: MP4, 1280×720, ~30 fps, ~40 seconds per clip
Collision timestamp: time_of_event (median 19.8s, range 3.0–56.8s)
Alert timestamp:     time_of_alert (avg 1.6s before event, range 0.03–4.47s)
```

The `time_of_event` column is the ground-truth impact moment.  
The `time_of_alert` column marks when an ADAS alert fired — a natural definition of the "danger window".

---

## Four Phases at a Glance

```
Phase 1 ── Build annotation tool (web app)          ~2 weeks
    │
    ▼
Phase 2 ── Annotate BDD100K frames + Nexar frames   ~3–4 weeks
    │       (~3,000–5,000 BDD100K + ~500 Nexar)
    ▼
Phase 3 ── Train YOLO26 with homography head        ~1–2 weeks (GPU)
    │   Stage A: Enable geometry phase in existing config
    │   Stage B: Add Nexar collision loss (Stage C in original doc)
    ▼
Phase 4 ── Integrate into bev/ pipeline             ~1 day
```

> **Note on naming**: The original plan had 3 training stages (A, B, C). Because the existing YOLO26 checkpoint already completed what was called Stage A (multi-task pre-training on BDD100K), the real training work is Stage B (geometry head on annotated labels) and Stage C (Nexar collision fine-tuning), here renamed Stage A and Stage B for clarity.

---

## Phase 1 — Build the Annotation Tool

### Design decision: web-based

The annotation tool runs as a **local web server** (FastAPI backend + plain HTML/JS frontend) accessible from any browser on the same network — laptop, tablet, or remote machine. No desktop GUI libraries are needed.

Access pattern:
- On the GPU machine: `http://localhost:8000`
- From another device on the same network: `http://<machine-ip>:8000`
- Over SSH tunnel: `ssh -L 8000:localhost:8000 user@machine` then `http://localhost:8000`

### What the tool must do

1. Load one video frame (from BDD100K image or Nexar video clip).
2. Auto-run `Yolo26Detector` server-side to get `da_mask`, `ll_mask`.
3. Auto-run `compute_bev_homography()` from `bev/pipeline/geometry.py` to get an initial quad estimate.
4. Serve two images to the browser:
   - **Left**: original frame with da/ll overlay and 4 draggable quad handles (SVG circles).
   - **Right**: BEV image, re-fetched from the server whenever a handle moves.
5. Let the annotator drag handles until the BEV looks geometrically correct.
6. Save the label to a JSONL file on the server and advance to the next frame.

### Recommended folder structure

Create a new top-level folder: `annotation_tool/`

```
annotation_tool/
├── server.py            # FastAPI app — all API endpoints
├── pipeline_runner.py   # Server-side: loads frame, runs detector, returns initial quad
├── label_writer.py      # Appends JSON label to JSONL file (thread-safe)
├── sampler.py           # Stratified frame sampler (BDD100K + Nexar)
├── static/
│   ├── index.html       # Single-page annotation UI
│   ├── annotator.js     # Drag handle logic, BEV live-update, save/skip actions
│   └── style.css
└── README.md
```

### Stack

```bash
conda run -n bev pip install fastapi "uvicorn[standard]" python-multipart
# All other dependencies (torch, cv2, numpy) already in the bev env
```

Start the server:

```bash
cd annotation_tool
conda run -n bev uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```

### API design (`server.py`)

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/frame/next` | Return next frame as JPEG + auto quad + frame metadata |
| `GET` | `/frame/{id}` | Return a specific frame by index |
| `POST` | `/bev` | Accept current quad, return warped BEV JPEG |
| `POST` | `/save` | Accept final quad + metadata, write to JSONL, advance |
| `POST` | `/skip` | Mark frame as skipped, advance |
| `GET` | `/stats` | Return progress counts (saved, skipped, remaining) |

The `/bev` endpoint is called **on every mouse move** in the browser. Keep it fast:

```python
@app.post("/bev")
async def compute_bev(body: BevRequest):
    # body.quad: list of 4 [x,y] pairs in original image coords
    src = np.array(body.quad, dtype=np.float32)
    dst = make_dst_quad(canvas_w=640, canvas_h=480, margin=0.2)
    H = cv2.getPerspectiveTransform(src, dst)
    bev = cv2.warpPerspective(current_frame, H, (640, 480))
    _, buf = cv2.imencode(".jpg", bev, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(content=buf.tobytes(), media_type="image/jpeg")
```

Target round-trip latency: < 80 ms on LAN (JPEG encode + network). Debounce mouse events to 50 ms in JS to avoid flooding the server.

### UI layout (browser)

```
┌──────────────────────────────────┬───────────────────────────────────────┐
│  FRAME CANVAS  (SVG overlay)     │  BEV IMG  640×480                     │
│  scaled to fit browser window    │                                       │
│                                  │  Refreshed via POST /bev on drag      │
│  - da_mask green fill (PNG)      │   - drivable area (orange)            │
│  - ll_mask red overlay (PNG)     │   - lane lines (red)                  │
│  - 4 colour-coded SVG circles:   │                                       │
│    TL=cyan  TR=magenta           │  Lane lines should be:                │
│    BL=yellow  BR=white           │  • roughly vertical/parallel          │
│  - SVG polyline trapezoid edges  │  • not giant diagonal stripes         │
│                                  │                                       │
└──────────────────────────────────┴───────────────────────────────────────┘
 road_width_m: [====|] 7.0 m    horizon_y: [====|] 0.40 (fraction)

 [← Prev]  [Skip]  [Reset to Auto]  [Mark as Hard]  [Save & Next →]

 Frame 0142 / 5000  |  auto_was_correct: YES  |  Saved today: 47
```

### `annotator.js` implementation notes

- SVG circles overlaid on a `<img>` tag (the frame JPEG). Coordinates tracked in **original image space** — scale up/down only for display.
- Drag events update an in-memory `quad` array, then debounce-POST to `/bev`.
- On response, swap the BEV `<img>` src to the returned JPEG URL (object URL or data URI).
- Keyboard shortcuts: `→` or `Enter` = Save & Next, `s` = Skip, `r` = Reset to Auto, `h` = Mark Hard.
- `auto_was_correct` is set to `true` only if the annotator clicks Save without moving any handle.

```javascript
// Debounced BEV update
const updateBEV = debounce(async () => {
  const resp = await fetch('/bev', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ quad: currentQuad })
  });
  const blob = await resp.blob();
  bevImg.src = URL.createObjectURL(blob);
}, 50);

// Called on every SVG circle drag
circle.addEventListener('mousemove', (e) => {
  if (!dragging) return;
  currentQuad[handleIdx] = toImageCoords(e.clientX, e.clientY);
  updateBEV();
});
```

### `pipeline_runner.py` implementation notes

Wire into the existing `bev/` package without copying code:

```python
import sys
sys.path.insert(0, str(Path(__file__).parents[1] / "bev"))
from pipeline.yolo26_detector import Yolo26Detector
from pipeline.geometry import compute_bev_homography
```

Load the `joint_finetune.pt` checkpoint (it already runs da/ll segmentation). Keep the detector loaded in memory for the lifetime of the server process — do **not** reload it on every `/frame/next` request.

### `label_writer.py` output format

```json
{
  "frame_path": "bev_yolo26/dataset/public/bdd100k/train/images/a7fcf371-0688b3cc.jpg",
  "source": "bdd100k",
  "scene_type": "city street",
  "auto_src_quad": [[320,310],[960,310],[1180,680],[100,680]],
  "refined_src_quad": [[330,305],[950,305],[1190,690],[90,690]],
  "H_matrix": [[1.02,0.0,12.0],[0.001,1.05,-8.0],[0.0002,-0.0001,1.0]],
  "road_width_m": 7.0,
  "annotator_confidence": "high",
  "auto_was_correct": false
}
```

Save to: `annotations/bdd100k_homography_labels.jsonl`  
Save Nexar to: `annotations/nexar_homography_labels.jsonl`

### `sampler.py` — what to sample

**BDD100K** (target: ~3,000–5,000 frames):

```python
# Filter before annotation
skip if compute_bev_homography() returns None  # sparse mask
skip if da_mask pixel count < 5,000            # barely any road
skip if top_width > bottom_width               # inverted trapezoid (intersection)
```

Scene stratification targets:

| Scene type | Target count |
|---|---|
| Highway / freeway | 800 |
| City street | 1,000 |
| Residential / rural | 500 |
| Intersection / complex | 400 |
| Night / adverse weather | 300 |
| **Total** | **~3,000** |

Use the `attributes` field in `bdd100k_labels_images_train.json` to filter by scene, weather, and time of day.

**Nexar** (target: ~500 frames from collision clips only):

```python
import cv2, csv

with open("nexar/train.csv") as f:
    rows = list(csv.DictReader(f))

collision_rows = [r for r in rows if r["target"] == "1"]

for r in collision_rows:
    cap = cv2.VideoCapture(f"nexar/train/{r['id']}.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS)
    t_event = float(r["time_of_event"])
    t_alert = float(r["time_of_alert"])

    # Sample frames in 3 windows:
    windows = {
        "pre_impact":  (t_event - 2.0, t_event - 0.5),   # ~45 frames
        "near_impact": (t_event - 0.5, t_event),           # ~15 frames
        "alert_zone":  (t_alert, t_event),                 # spans alert → impact
    }
    # Extract 1 frame per second in each window
```

Target Nexar split:

| Category | Target |
|---|---|
| Pre-impact (−2s to −0.5s) | 150 |
| Near-impact (−0.5s to 0s) | 150 |
| Non-collision reference | 200 |
| **Total** | **~500** |

### Annotation quality criteria (for annotators)

The BEV is correct when:
1. Lane lines appear **roughly vertical and parallel** (not diagonal slabs).
2. The drivable area forms a **trapezoid shape**, wider at the bottom.
3. Vehicle bounding boxes have **plausible aspect ratios** — not squeezed or stretched.
4. The horizon is near the **top quarter** of the BEV canvas.
5. When uncertain between two valid positions, choose the one with more parallel lanes.

### Phase 1 deliverable

A running web server where one annotator can label a BDD100K frame in under 30 seconds on average from any browser. `auto_was_correct = True` frames are one keyboard press (`Enter`).

---

## Phase 2 — Produce the Labeled Dataset

### Dataset file structure

```
annotations/
├── bdd100k_homography_labels.jsonl      # ~3,000–5,000 labels
├── nexar_homography_labels.jsonl        # ~500 labels
├── combined_homography_labels.jsonl     # merged, shuffled
└── splits/
    ├── train.jsonl     # 80%
    ├── val.jsonl       # 10%
    └── test.jsonl      # 10%  (held out — never touch until final evaluation)
```

### Consistency checks between sessions

After each ~200-frame session:
- Load 20 random saved labels and visually verify the BEV looks correct.
- Track `auto_was_correct` rate — target > 50% means the auto-estimate already works well.
- Track mean quad correction magnitude — large corrections reveal which scene types are hardest.

### Dataset statistics to report in thesis

- Distribution of `auto_was_correct` by scene type.
- Histogram of quad correction magnitude (how far from auto in pixels).
- Inter-annotator agreement on a 100-frame overlap set (if 2+ annotators).

---

## Phase 3 — Training

### Stage A — Enable the geometry head on the existing checkpoint

This is the smallest training change possible, using the existing framework.

**Step A1 — Edit the YAML config** (`bev_yolo26/config/experiments/yolo26s_multitask.yaml`):

```yaml
# Change this:
    - name: geometry_head
      enabled: false

# To this:
    - name: geometry_head
      enabled: true
      epochs: 40
      image_size: [640, 640]
      learning_rate: 0.0001
      freeze_backbone: true      # freeze encoder for first 10 epochs
      tasks:
        detection: false         # no det loss in this phase
        drivable_area: false     # perception heads already converged
        lane_lines: false
        geometry: true
```

**Also enable the geometry head in the model config**:

```yaml
model:
  geometry_head:
    enabled: true       # was: false
    output_dim: 8       # 4 quad points × 2 coords (x, y), normalized to [0, 1]
```

**Step A2 — Add a geometry dataset loader**

The existing `utils/data.py` handles BDD100K detection/segmentation. A new loader must:
- Read `annotations/splits/train.jsonl`.
- Return `geometry_target: Tensor(8,)` alongside the image.
- Normalize quad coordinates to `[0, 1]` by image width and height.
- Set `geometry_valid = True` only for frames that have an H label.

**Step A3 — Mixed batches**

For each mini-batch during the geometry phase:
- 80% of samples from full BDD100K (no H label required — `geometry_valid = False`).
- 20% from the annotated subset (`geometry_valid = True`).

The `geometry_loss()` in `utils/losses.py` already accepts a `valid` mask — it will skip un-labeled samples automatically.

**Step A4 — Loss details**

The existing `geometry_loss()` uses Huber (smooth L1). Add a reprojection term for better geometric quality:

```python
# After training converges on quad L1, add this auxiliary term:
# Project visible lane points through predicted H vs annotated H.
# L_reproj = mean L2 distance of projected points in BEV space.
# Use lambda_reproj = 0.2 (keep small to avoid dominating the quad loss).
```

**Step A5 — Train**

```bash
cd bev_yolo26
conda run -n bev python src/train.py \
    --config config/experiments/yolo26s_multitask.yaml
```

Start from `joint_finetune.pt` (already trained). The trainer will resume from the last completed phase and execute the `geometry_head` phase.

**Stage A convergence targets** (before moving to Stage B):

| Metric | Target |
|---|---|
| Detection mAP@50 | ≥ checkpoint value (no regression) |
| Drivable-area IoU | ≥ checkpoint value − 0.02 |
| Lane-line IoU | ≥ checkpoint value − 0.02 |
| Quad L1 error (val, normalized) | < 0.03 (~20 px at 640×640) |
| Reprojection error (val, BEV-space) | < 15 px |

Save best model as `checkpoint/stage_a_geometry.pt`.

---

### Stage B — Nexar collision fine-tuning

**Goal**: improve robustness under the exact conditions where near-miss detection is needed.

**Step B1 — Frame extraction from Nexar clips**

Write `annotation_tool/sampler.py` to also extract Nexar frames as image files for training:

```python
# For each collision clip with time_of_event:
# Extract frames in [t_event - 10s, t_event] at ~2 fps
# Save to: bev_yolo26/dataset/public/nexar/extracted/{clip_id}/{frame_idx}.jpg
# Record: clip_id, frame_time, t_event, t_alert in a manifest JSONL
```

**Step B2 — Collision loss**

The collision loss operates on the BEV distance between the ego footprint and the impact actor at the annotated impact frame:

$$
\mathcal{L}_{collision} = \max\!\left(0,\ d_{bev}(t_{impact}) - d_{contact}\right)
$$

where:
- $d_{bev}(t_{impact})$ = L2 distance between ego and actor box centers in BEV space at frame $t_{impact}$.
- $d_{contact}$ = 1.5 m (expected maximum contact distance, bumper-to-bumper).

Apply a **temporal ramp** over the last 10 frames before impact (weights 0.1 → 1.0) to smooth the signal.

**Step B3 — Temporal smoothness loss**

Penalize abrupt changes in the predicted quad between consecutive frames:

$$
\mathcal{L}_{temporal} = \frac{1}{T-1} \sum_{t=1}^{T-1} \| \hat{q}_t - \hat{q}_{t-1} \|_2
$$

**Step B4 — Mixed batches for Stage B**

| Source | Fraction | Label type |
|---|---|---|
| BDD100K (random sample) | 60% | det + seg + lane + H (where annotated) |
| Nexar with H labels (Phase 2 annotations) | 25% | H label available |
| Nexar without H labels (collision clips only) | 15% | only `L_collision` signal |

**Step B5 — Frozen layers**

Freeze the backbone, detection head, drivable-area head, and lane-line head. Only the geometry head weights are updated. This prevents the collision signal from corrupting the BDD100K features.

**Step B6 — Hyperparameter schedule**

| Epoch | $\lambda_{coll}$ | $\lambda_{temp}$ |
|---|---|---|
| 1–5 | 0.05 | 0.1 (warmup) |
| 6–15 | 0.20 | 0.2 |
| 16–25 | 0.30 | 0.1 |

Save best model as `checkpoint/stage_b_nexar.pt`.

---

## Phase 4 — Pipeline Integration

### One-line swap in `bev/run.py`

```python
# Current code (mask-extremes method):
homography, scale_factor = compute_bev_homography(da_mask, canvas_w, canvas_h)

# New code (learned geometry head):
dets, da_mask, ll_mask, pred_quad = detector(im0)   # Yolo26Detector already returns geometry
src_quad = denormalize_quad(pred_quad, orig_w, orig_h)   # multiply by image dims
dst_quad = make_dst_quad(canvas_w, canvas_h, margin=0.2)
homography = cv2.getPerspectiveTransform(src_quad.astype(np.float32), dst_quad)
```

Update `bev/pipeline/yolo26_detector.py` to expose the geometry output:

```python
# In _decode_geometry():
if outputs.get("geometry") is not None:
    quad_norm = torch.sigmoid(outputs["geometry"]).squeeze(0).cpu().numpy()  # (8,)
    return quad_norm   # caller denormalizes
return None
```

**Fallback**: retain `compute_bev_homography()` for frames where:
- `pred_quad is None` (geometry head disabled in checkpoint).
- The predicted quad has negative area or condition number > 50 (degenerate prediction).

### Test on previously broken videos

```bash
cd bev
# Test wide-road failure case
conda run -n bev python run.py \
    --model-type yolo26 \
    --weights "../bev_yolo26/checkpoint/stage_b_nexar.pt" \
    --source "../previous/Source Code - Demo/test/00998.mp4" \
    --canvas-width 800 --save-tracks --device 0

# Compare BEV output before/after side by side
```

The geometry head should produce a correctly tapered BEV for `00998.mp4` (wide 6-lane road) because it was trained to regress the quad directly from image content rather than inferring it from the mask extremes.

---

## Phase 4 — Evaluation and Ablation

### Ablation table (5 configurations)

| Configuration | Stage A | Stage B | Expected weakness |
|---|---|---|---|
| **Baseline** | mask-extremes only | — | Fails on wide/multi-lane roads |
| **Geometry head (no Nexar)** | ✅ annotated labels | — | May underperform on extreme dynamics |
| **Geometry + Nexar** | ✅ | ✅ collision loss | Full pipeline |
| **Nexar only (no H labels)** | collision signal only | — | Weak — verifies Nexar is not sufficient alone |
| **Auto-correct subset** | 50% "easy" frames only | — | Verifies annotation effort is needed |

### Metrics to report

**Homography quality** (primary contribution):

| Metric | How to measure |
|---|---|
| Quad L1 error (normalized) | Mean abs error vs. annotated labels on `test.jsonl` |
| BEV reprojection error (px) | Lane points projected through predicted vs. annotated H |
| BEV visual correctness (1–5) | Human rating on 50 sampled test frames |
| Wide-road score | Reprojection error on highway/multi-lane subset specifically |

**Task regression** (verify no degradation):

| Metric | Dataset |
|---|---|
| mAP@50 | BDD100K val |
| Drivable-area IoU | BDD100K val |
| Lane-line IoU | BDD100K val |

**Nexar robustness**:

| Metric | Description |
|---|---|
| BEV distance at impact (m) | Median $d_{bev}(t_{impact})$ on Nexar collision test set |
| Frame-to-frame H variance | Temporal smoothness on Nexar non-collision clips |

---

## Dependency Graph

```
Phase 1 (annotation tool)
    │
    ▼
Phase 2 (annotate 3k–5k BDD100K frames)
    │                               │
    ▼                               ▼
Stage A training               Phase 2 Nexar frames
(geometry head on H labels)   (sampler extracts from clips)
    │                               │
    ▼                               ▼
                        Stage B training
                    (Nexar collision loss)
                            │
                            ▼
                Phase 4 (pipeline integration + eval)
```

Stages A and Nexar frame extraction can run in parallel if two people are working.

---

## Effort Estimate

| Task | Estimated effort |
|---|---|
| Phase 1 — web annotation tool (FastAPI + HTML/JS) | 6–10 days |
| Phase 2 — Annotate 3,000 BDD100K frames | 15–25 hours annotation time |
| Phase 2 — Nexar frame sampler script | 1–2 days |
| Phase 2 — Annotate ~500 Nexar frames | 5–10 hours annotation time |
| Stage A — Config edit + geometry data loader | 2–3 days |
| Stage A — GPU training (geometry head, 40 epochs) | 1–2 days GPU wall time |
| Stage B — Collision loss + Nexar loader | 3–5 days |
| Stage B — GPU training (25 epochs) | 0.5–1 day GPU wall time |
| Phase 4 — Integration + test | 1 day |
| Phase 4 — Evaluation + ablation | 3–5 days |

**Critical path**: Phase 1 → Phase 2 BDD100K annotation → Stage A training.  
Everything else can be done in parallel or is already done.

---

## Practical Notes

### Loss scale mismatch (most common training failure)

At the start of Stage A, `L_quad ≈ 0.5` (random predictions on [0,1]) while `L_det ≈ 0.05` (already converged). Without normalization, `L_quad` will dominate and destroy the perception heads.

**Fix**: for the first 5 epochs, compute the running average of `L_quad` and scale `lambda_hom` so that `lambda_hom * L_quad` approximately matches the magnitude of `L_det`.

### Only annotate highway frames first

Annotating in order of impact: highway → city → rural → intersections. Highway frames fix the `00998.mp4` failure most directly.

### `auto_was_correct = True` frames still count

Do not discard frames where the auto-estimate was already correct. They are valid training examples that reinforce correct behaviour. They are also faster to annotate (one click).

### Use EMA weights for evaluation

The YOLO26 trainer maintains an EMA copy of the model. Always validate against EMA weights, not raw weights. The trainer already does this — do not change this behaviour.

### Nexar test set is unlabeled

The Nexar test set (1,344 clips) has no `time_of_event` labels. Use it only for qualitative visualization, not for computing `d_bev(t_impact)`.

### Thesis novelty statement

The novel contribution is the **combined strategy**:
1. Direct human-verified homography labels (no prior work on dashcam BEV does this at scale).
2. Multi-task learning forces geometry-aware features.
3. Nexar collision loss penalizes unrealistic BEV configurations specifically under dangerous dynamics.

Each component can be ablated independently — which is exactly the ablation table above.
