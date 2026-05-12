# Combined Plan: Annotation Tool + Multi-Task YOLO26 + Nexar Refinement

> This document is the actionable execution plan for the combined Idea 2 + Idea 3 strategy.  
> Previous opinion documents: `annotation-tool-homography-opinion.md`, `multitask-homography-training-opinion.md`.

---

## Overview

The plan has four phases executed in strict sequence:

```
Phase 1 ── Build annotation tool
    │
    ▼
Phase 2 ── Annotate BDD100K + Nexar frames → explicit H labels
    │
    ▼
Phase 3 ── Train YOLO26 multi-task with homography head
    │   Stage A: BDD100K baseline (det + seg + lane)
    │   Stage B: Add homography head on annotated subset
    │   Stage C: Fine-tune on Nexar collision for robustness
    ▼
Phase 4 ── Evaluate, ablate, and integrate into bev/ pipeline
```

**Role of each idea in the combination:**

| Component | Role in this plan | Why |
|---|---|---|
| Annotation tool (Idea 3) | Produces direct H labels | Strong supervised signal for the homography head |
| BDD100K multi-task (Idea 2) | Trains the shared encoder and all three perception heads | Dense, diverse coverage; forces geometry-aware features |
| Nexar collision (Idea 2) | Stage C fine-tuning only | Stress-tests and refines under extreme dynamics |

---

## Phase 1 — Build the Annotation Tool

### Goal

A desktop GUI that runs the current BEV pipeline on a single frame, displays the result, lets a human correct the quad handles until the BEV looks right, and saves the label.

### Step 1.1 — Choose the GUI stack

**Recommended**: Python + OpenCV + a lightweight GUI framework.

Options in order of recommendation:

| Option | Pros | Cons |
|---|---|---|
| **PyQt5 + OpenCV** | Native desktop, fast rendering, mature | Requires PyQt5 install |
| **Gradio (web)** | Easy to launch, works remotely | Slightly slower interaction |
| **tkinter + OpenCV** | Already in stdlib | Harder to build smooth drag handles |

**Decision**: use **PyQt5** (or PySide6) because drag-handle interactivity is the core UX requirement. OpenCV's `imshow` does not support drag events natively.

### Step 1.2 — Implement core modules

Create a new top-level folder: `annotation_tool/`.

```
annotation_tool/
├── app.py               # main window entry point
├── canvas.py            # left panel: frame + draggable quad handles
├── bev_canvas.py        # right panel: live BEV render
├── pipeline_runner.py   # thin wrapper around bev/pipeline/ calls
├── label_writer.py      # saves JSON label files
├── sampler.py           # BDD100K / Nexar frame sampling + filtering
└── README.md
```

**`canvas.py` responsibilities:**
- Render the original frame as a QLabel or QGraphicsScene.
- Draw four filled circle handles at `[TL, TR, BR, BL]` positions.
- Detect mouse press/drag on each handle and update their coordinates.
- Emit a `quad_changed` signal whenever a handle moves.

**`bev_canvas.py` responsibilities:**
- Receive the current quad and `road_width_m` value.
- Call `cv2.getPerspectiveTransform(src, dst)` to produce H.
- Call `render_bev()` from `bev/pipeline/visualizer.py` and display the result.
- Re-render in real-time as the quad changes (target < 100 ms latency).

**`pipeline_runner.py` responsibilities:**
- Load one frame.
- Run `YOLOPv2Detector` to get `da_mask` and `ll_mask`.
- Run `compute_bev_homography()` to get the initial auto-estimate quad.
- Return `(frame, da_mask, ll_mask, initial_quad)`.

**`label_writer.py` responsibilities:**
- Accept the final `(auto_quad, refined_quad, H, road_width_m, confidence, auto_was_correct)` tuple.
- Append to a JSONL file: `annotations/bdd100k_homography_labels.jsonl`.

### Step 1.3 — Implement the UI layout

```
┌──────────────────────────────────┬───────────────────────────────────────┐
│  FRAME PANEL                     │  BEV PANEL                            │
│  1280×720 (or scaled to fit)     │  640×480                              │
│                                  │                                       │
│  Overlay:                        │  Live-rendered BEV showing:           │
│   - green drivable area          │   - drivable area (orange)            │
│   - red lane lines               │   - lane lines (red)                  │
│   - coloured quad edges          │   - vehicle boxes (if det available)  │
│   - 4 draggable ● handles        │                                       │
│     (TL=cyan, TR=magenta,        │                                       │
│      BL=yellow, BR=white)        │                                       │
│                                  │                                       │
└──────────────────────────────────┴───────────────────────────────────────┘

 road_width_m: [====|====] 7.0 m        horizon_y: [====|====] 0.4 (frac)

 [← Prev]  [Skip]  [Reset to Auto]  [Mark as Hard]  [Save & Next →]

 Status: frame 0142 / 5000  |  auto_was_correct: YES  |  session: 47 saved today
```

### Step 1.4 — Annotation acceptance criteria (document for annotators)

Write and include in the tool's README:

1. **Lane lines** in the BEV should appear roughly **straight and parallel** to the vertical canvas axis.
2. **Road boundaries** (left and right edges of the drivable area) should appear as approximately **vertical bands**, not diagonal slabs.
3. **Vehicle boxes**, if visible, should have **plausible aspect ratios** — not extremely squashed or stretched.
4. The **horizon** should sit near the **top third** of the BEV canvas; the near road should fill the bottom two-thirds.
5. When in doubt between two acceptable positions, choose the one where lane lines are most parallel.

### Step 1.5 — Test the tool

Before annotating real data:
- Test on `test/01104.mp4` frame 1 — verify live BEV updates within 100 ms of handle drag.
- Test on `previous/Source Code - Demo/test/00998.mp4` — verify that manually correcting the quad fixes the wide-road distortion visible in the quality analysis.
- Test Save/Next loop: load 10 frames from BDD100K, annotate, verify JSONL content is correct.

**Deliverable**: a working tool where one annotator can label a frame in under 30 seconds on average.

---

## Phase 2 — Annotate BDD100K + Nexar Frames

### Goal

Produce ~3,000–5,000 human-verified homography labels. Split: ~90% BDD100K, ~10% Nexar.

### Step 2.1 — Sample BDD100K frames (stratified)

BDD100K has metadata for scene type, weather, and time of day. Use `sampler.py` to select frames balanced across:

| Category | Target count | Notes |
|---|---|---|
| Highway / freeway | 800 | Wide multi-lane; most relevant to failure case |
| City street | 1,000 | Diverse lane counts and widths |
| Residential / rural | 500 | Narrow roads; model must learn both ends of range |
| Intersection / complex | 400 | Hardest for homography; include intentionally |
| Night / adverse weather | 300 | For robustness; harder to annotate |
| **Total BDD100K** | **~3,000** | |

**Filtering before annotation** (apply in `sampler.py`):
- Skip frames where `compute_bev_homography()` returns `None` (mask too sparse).
- Skip frames where `len(da_mask pixels) < 5,000` (barely any road visible).
- Skip frames where the auto-quad has a condition number > 50 (degenerate geometry already).

### Step 2.2 — Sample Nexar collision clips

Select frames from collision clips covering the pre-impact, near-impact, and post-impact window. Do **not** annotate only the exact crash frame; the model needs context frames too.

| Category | Target count | Notes |
|---|---|---|
| Pre-impact (−2 s to −0.5 s) | 150 | Road geometry is still useful |
| Near-impact (−0.5 s to 0 s) | 150 | Highest annotation effort; often blurry |
| Post-impact (0 s to +1 s) | 50 | Optional; geometry may be too chaotic |
| Non-collision Nexar driving | 150 | Balance the dataset; avoid 100% crash bias |
| **Total Nexar** | **~500** | |

**Note**: Nexar near-impact frames are often motion-blurred. If annotation confidence is "low" for more than 20% of near-impact frames, drop them from the labeled set and use them only as unlabeled validation.

### Step 2.3 — Run annotation sessions

Practical logistics:

- Annotate in sessions of ~200 frames per sitting.
- After each session, run a consistency check: load 20 random saved labels and verify visually that the BEV looks correct.
- If any annotator's labels diverge from the guideline, re-annotate that session.
- Track `auto_was_correct` flag: if the auto-estimate was already correct, annotation is one click. Target >50% auto-correct rate (this is a validation of the current pipeline too).

### Step 2.4 — Build the labeled dataset

After annotation, create the final training dataset:

```
annotations/
├── bdd100k_homography_labels.jsonl      # ~3,000 labels
├── nexar_homography_labels.jsonl        # ~500 labels
├── combined_homography_labels.jsonl     # merged, shuffled
└── splits/
    ├── train.jsonl       # 80%
    ├── val.jsonl         # 10%
    └── test.jsonl        # 10%  (held out, never touched until final eval)
```

Each entry:

```json
{
  "frame_path": "bdd100k/images/train/00012345.jpg",
  "dataset": "bdd100k",
  "scene_type": "highway",
  "weather": "clear",
  "time_of_day": "daytime",
  "auto_src_quad": [[320, 310], [960, 310], [1180, 680], [100, 680]],
  "refined_src_quad": [[330, 305], [950, 305], [1190, 690], [90, 690]],
  "H_matrix": [[...], [...], [...]],
  "road_width_m": 14.0,
  "annotator_confidence": "high",
  "auto_was_correct": false
}
```

**Dataset statistics to report in the thesis**:
- distribution of `auto_was_correct` by scene type,
- distribution of quad correction magnitude (how much was the auto estimate off?),
- inter-annotator agreement on a 100-frame overlap set (if multiple annotators).

---

## Phase 3 — Train YOLO26 Multi-Task with Homography Head

### Architecture design

```
Input frame (3 × 640 × 640)
      │
      ▼
YOLO26 backbone (CSPDarknet or EfficientNet-B3)
  [shared weights across all tasks]
      │
  ────┬──────────────────────────────────────────────┐
      │                                              │
      ▼                                              ▼
FPN neck → Detection head                  Segmentation neck
(existing YOLO detection)                       │
                                           ─────┴──────────────────┐
                                           │                        │
                                           ▼                        ▼
                                  Drivable-area head          Lane-line head
                                  (binary mask H×W)           (binary mask H×W)
                                           │
                                           ▼
                                  Homography head
                                  (lightweight MLP on pooled features)
                                  Predicts: 8 floats (4 × xy quad points)
                                  Normalized to [0, 1] by image W and H
```

**Homography head design** (simple is better):

```python
HomographyHead(
    in_channels = 256,        # from shared neck
    hidden_dim  = 512,
    out_dim     = 8           # [tl_x, tl_y, tr_x, tr_y, br_x, br_y, bl_x, bl_y]
):
    GlobalAveragePool(in_channels → [B, C])
    Linear(C, hidden_dim) + ReLU + Dropout(0.3)
    Linear(hidden_dim, hidden_dim // 2) + ReLU
    Linear(hidden_dim // 2, 8)
    Sigmoid()                 # clamp output to [0, 1]
```

The sigmoid ensures predicted quad coordinates are bounded. Denormalize to pixel coords during inference by multiplying by `(img_w, img_h)`.

### Stage A — Multi-task pre-training on full BDD100K (no homography head)

**Dataset**: full BDD100K (~70K train, ~10K val, ~10K test).  
**Labels used**: detection boxes, drivable-area masks, lane-line masks.  
**Epochs**: 100–150 until all three task metrics plateau.  
**Batch size**: 16 (adjust to GPU VRAM).

**Loss**:

$$
\mathcal{L}_A = \lambda_{det} \cdot \mathcal{L}_{det} + \lambda_{seg} \cdot \mathcal{L}_{seg} + \lambda_{lane} \cdot \mathcal{L}_{lane}
$$

Recommended initial weights:

| Weight | Value | Rationale |
|---|---|---|
| $\lambda_{det}$ | 1.0 | Detection is well-studied; standard weight |
| $\lambda_{seg}$ | 2.0 | Drivable-area is key for geometry; upweight slightly |
| $\lambda_{lane}$ | 3.0 | Lane lines are the strongest homography signal; upweight most |

**Note on loss balancing**: if any single task's validation metric stagnates while others improve, increase its $\lambda$ by 0.5 and continue. Do not use automated uncertainty weighting in Stage A — it adds complexity; use manual tuning first.

**Convergence targets before moving to Stage B**:

| Metric | Target |
|---|---|
| Detection mAP@50 on BDD100K val | > 0.40 |
| Drivable-area IoU on BDD100K val | > 0.80 |
| Lane-line IoU on BDD100K val | > 0.55 |

If any target is missed, do not proceed to Stage B. Debug the corresponding head first.

**Checkpoint**: save the best model as `checkpoints/stage_a_best.pt`.

### Stage B — Add homography head with explicit annotation labels

**Dataset**: mixed batches per mini-batch:
- 80% from full BDD100K (all three perception tasks, no H label required),
- 20% from the annotated subset (~3,000–5,000 frames with H labels).

**Frozen layers**: freeze the backbone encoder for the first 10 epochs of Stage B, then unfreeze and fine-tune with a low learning rate (`1e-5`). This prevents catastrophic forgetting of Stage A features.

**Loss**:

$$
\mathcal{L}_B = \mathcal{L}_A + \lambda_{hom} \cdot \mathcal{L}_{hom}
$$

where:

$$
\mathcal{L}_{hom} = \mathcal{L}_{quad}(\hat{q}, q^*) + \lambda_{reproj} \cdot \mathcal{L}_{reproj}(H(\hat{q}), H(q^*), \text{lane\_pts})
$$

- $\mathcal{L}_{quad}$: Huber (smooth L1) loss on 8 normalized quad coordinates,
- $\mathcal{L}_{reproj}$: mean L2 distance after projecting visible lane points through predicted vs. annotated H; set $\lambda_{reproj} = 0.2$,
- initial $\lambda_{hom} = 1.0$.

**Epochs**: 30–50.  
**Learning rate**: 1e-4 for unfrozen stages, 1e-5 for backbone.  
**Checkpoint**: save best as `checkpoints/stage_b_best.pt`.

**Convergence targets before moving to Stage C**:

| Metric | Target | Notes |
|---|---|---|
| Detection mAP@50 | ≥ Stage A value | No regression allowed |
| Seg IoU, Lane IoU | ≥ Stage A values − 0.02 | Slight drop acceptable |
| Quad L1 error (val) | < 0.03 normalized | ~20 px error at 640×640 |
| Reprojection error (val) | < 15 px BEV-space | |

### Stage C — Nexar collision fine-tuning

**Goal**: improve robustness under extreme dynamics without harming BDD100K performance.

**Dataset**: mixed batches:
- 60% Stage B training data (BDD100K, all tasks),
- 25% Nexar annotated frames (with H labels from Phase 2),
- 15% Nexar un-annotated frames (no H label; used only for `L_collision`).

**Loss**:

$$
\mathcal{L}_C = \mathcal{L}_B + \lambda_{coll} \cdot \mathcal{L}_{collision} + \lambda_{temp} \cdot \mathcal{L}_{temporal}
$$

**`L_collision` definition** (for un-annotated Nexar frames with impact label):

At the annotated impact frame $t_{impact}$, compute the predicted BEV distance between ego footprint and impact-actor footprint:

$$
d_{bev}(t) = \| \text{BEV\_pos}_{ego}(t) - \text{BEV\_pos}_{actor}(t) \|_2
$$

Then:

$$
\mathcal{L}_{collision} = \max\big(0,\ d_{bev}(t_{impact}) - d_{contact}\big)
$$

where $d_{contact}$ is the expected maximum contact distance (e.g., 1.5 m for bumper-to-bumper). Use a **temporal ramp** over $[t_{impact} - 10, t_{impact}]$ to smooth noise.

**`L_temporal` definition** (for Nexar clips with multiple frames):

$$
\mathcal{L}_{temporal} = \frac{1}{T-1} \sum_{t=1}^{T-1} \| H_t - H_{t-1} \|_F
$$

This penalizes abrupt homography changes between consecutive frames, encouraging temporal consistency.

**Hyperparameter schedule for Stage C**:

| Epoch | $\lambda_{coll}$ | $\lambda_{temp}$ | Note |
|---|---|---|---|
| 1–5 | 0.05 | 0.1 | Warmup; collision signal is introduced gently |
| 6–15 | 0.2 | 0.2 | Main refinement |
| 16–25 | 0.3 | 0.1 | Reduce temporal weight as geometry stabilizes |

**Frozen layers in Stage C**: freeze the backbone and perception heads (det, seg, lane). Only the homography head's weights are updated. This protects BDD100K task performance.

**Checkpoint**: save best as `checkpoints/stage_c_best.pt`.

---

## Phase 4 — Evaluation, Ablation, and Pipeline Integration

### Step 4.1 — Evaluation metrics

**Task metrics** (verify no regression):

| Metric | Dataset | Tool |
|---|---|---|
| mAP@50 | BDD100K test | standard YOLO eval |
| Drivable-area IoU | BDD100K test | pixel accuracy |
| Lane-line IoU | BDD100K test | pixel accuracy |

**Homography metrics** (primary research contribution):

| Metric | Description | How to measure |
|---|---|---|
| Quad L1 error | Mean normalized quad coordinate error vs. annotated labels | On held-out test.jsonl |
| BEV reprojection error | Mean pixel error for lane points projected through predicted vs. annotated H | On held-out test.jsonl |
| BEV visual correctness | Human rating (1–5 scale) of BEV panel quality | Sample 50 frames from test videos |
| Wide-road score | Reprojection error specifically on multi-lane highway frames | BDD100K highway subset |

**Collision metrics** (for Nexar robustness):

| Metric | Description |
|---|---|
| BEV distance at impact | Median `d_bev(t_impact)` on Nexar held-out test |
| Temporal smoothness | Variance of frame-to-frame H difference on Nexar driving clips |

### Step 4.2 — Ablation study

Run all five configurations and report all metrics for each:

| Configuration | Stage A | Stage B (H head) | Stage C (Nexar) |
|---|---|---|---|
| **Baseline** (current pipeline) | mask-extremes | — | — |
| **A only** | ✅ | — | — |
| **A + B** | ✅ | ✅ | — |
| **A + B + C** | ✅ | ✅ | ✅ |
| **A + B + C (annotation-only, no Nexar)** | ✅ | ✅ (all labels) | — |

This ablation isolates the contribution of each component and answers:
- Does multi-task pre-training alone improve homography?
- How much does explicit annotation add?
- How much does Nexar collision fine-tuning add?

### Step 4.3 — Integration into the bev/ pipeline

When `stage_c_best.pt` is ready, replace `pipeline/geometry.py` usage in `run.py`:

```python
# Before (current):
homography, scale_factor = compute_bev_homography(da_mask, canvas_w, canvas_h)

# After (new model):
dets, da_mask, ll_mask, pred_quad = model(img)
src_quad = denormalize_quad(pred_quad, orig_w, orig_h)
dst_quad = make_dst_quad(canvas_w, canvas_h, margin=0.2)
homography = cv2.getPerspectiveTransform(src_quad, dst_quad)
```

The rest of the pipeline (`visualizer.py`, `tracker.py`, `speed/`, `nearmiss/`) is unchanged.

**Fallback**: retain `compute_bev_homography()` as a fallback if the model predicts a degenerate quad (e.g., negative area, condition number > 50).

### Step 4.4 — Test on known bad videos

After integration, re-run on the previously broken videos and compare:

```bash
cd bev
python run.py --source "../previous/Source Code - Demo/test/00998.mp4" \
              --canvas-width 800 --save-tracks

python run.py --source "../previous/Source Code - Demo/test/00434.mp4" \
              --canvas-width 800 --save-tracks
```

Compare BEV output side-by-side with screenshots from before training. Document improvement visually.

---

## Notes, Risks, and Gotchas

### Architecture notes

1. **YOLO26 vs YOLOv8**: if the exact YOLO26 architecture is not publicly available, YOLOv8-n (nano) or YOLOv8-s (small) are reasonable drop-in replacements for single-GPU training. The multi-task head structure is the same regardless.

2. **Homography head output representation**: predicting 8 quad coordinates (normalized) is simpler and more interpretable than predicting the raw 3×3 H matrix. The H matrix can always be recomputed from the quad using `cv2.getPerspectiveTransform`, which avoids the numerical instability of directly regressing H entries.

3. **Do not mix the homography head gradient into perception heads in Stage C**: use gradient blocking (`param.requires_grad = False`) on the detection, seg, and lane heads during Stage C to prevent the collision loss from corrupting those task representations.

### Annotation tool notes

4. **Single annotator is fine for a thesis**; use inter-annotator consistency check on 100 frames overlap to quantify label quality. Report the mean correction magnitude in the thesis.

5. **`auto_was_correct = True`** frames should still be saved and included in training. Even when the auto-estimate is right, including it as a labeled example reinforces correct behaviour. Do not discard "easy" frames.

6. **Annotation order matters**: annotate highway frames first (most impactful for fixing `00998.mp4`), then city, then intersections.

### Training notes

7. **Loss scale mismatch is the #1 training failure mode.** At the start of Stage B, `L_quad` will be near 0.5 (random predictions on [0,1]) while `L_det` may be 0.05 (already converged). Normalize by initial loss magnitudes or use a running average to set $\lambda_{hom}$ adaptively for the first 5 epochs.

8. **Use exponential moving average (EMA) weights** during evaluation. YOLO-style training typically maintains an EMA copy of the model; use that for validation, not the raw weights.

9. **Checkpoint frequently** during Stage B. If loss balancing goes wrong, you want to be able to roll back to stage_a_best.pt rather than retrain from scratch.

10. **Mixed precision (fp16) training** is recommended for memory efficiency but can cause gradient underflow in the homography head due to small loss values. If you see NaN in quad predictions, disable fp16 for the homography head or use `GradScaler` tuning.

### Evaluation notes

11. **BEV visual correctness** (human rating) is as important as the numerical metrics. A 1-pixel improvement in reprojection error means nothing if the BEV still looks broken. Always include qualitative examples in the thesis.

12. **Stratify the held-out test set** (test.jsonl) the same way you stratified annotation. If your test set is 90% highway, metrics look good on highway but miss city failures.

13. **Report improvement over the mask-extremes baseline specifically on wide roads** (the known failure). That is the most compelling single comparison for the thesis.

### Dataset notes

14. **BDD100K license**: check the license before including labeled BDD100K frames in any public release. The BDD100K dataset is available for academic research but has redistribution restrictions.

15. **Nexar dataset license**: similarly verify before sharing the Nexar-annotated labels. The Nexar 2025 CVPRW paper's dataset terms should be checked.

16. **Annotation diversity**: if all your annotators are from the same background and have the same "mental model" of what a good BEV looks like, inter-annotator consistency will be high but the labels may all share the same systematic bias. Consider testing on an independent evaluator after training.

### Common failure scenarios to watch

| Failure | Symptom | Likely cause | Fix |
|---|---|---|---|
| Quad collapses to a point | All 8 outputs → 0.5 | `L_quad` dominated by other losses | Increase $\lambda_{hom}$ |
| Quad predictions are correct but BEV still looks wrong | Low quad error but high visual error | Reprojection loss not active | Enable $L_{reproj}$ |
| BDD100K task metrics drop in Stage B | mAP falls > 5% | Learning rate too high in Stage B | Lower to 1e-5, unfreeze gradually |
| Nexar fine-tuning hurts BDD100K metrics | mAP / IoU falls | Domain shift or $\lambda_{coll}$ too high | Reduce $\lambda_{coll}$, add more BDD100K to batches |
| Temporal smoothness loss causes drift | Homography drifts frame-to-frame | $\lambda_{temp}$ too high | Reduce to 0.05 |

---

## Summary Timeline (Thesis Context)

| Week | Activity |
|---|---|
| 1–2 | Build annotation tool (`annotation_tool/`) and test on 20 frames |
| 3–6 | Annotate 3,000 BDD100K frames (stratified) |
| 7 | Annotate 500 Nexar frames; build combined JSONL dataset with splits |
| 8–10 | Stage A training (multi-task BDD100K baseline) |
| 11–12 | Stage B training (add homography head on annotated subset) |
| 13 | Stage C training (Nexar collision fine-tuning) |
| 14 | Evaluation, ablation, integration into bev/ pipeline |
| 15 | Write up results, generate comparison figures, finalize thesis chapter |

This timeline assumes access to a single GPU (RTX 3060 or better). Stage A may take 2–3 days of training; Stage B 1–2 days; Stage C less than 1 day.

---

## Deliverables

At the end of this plan you will have:

1. **`annotation_tool/`**: a working semi-automatic homography annotation tool (novel research tool).
2. **`annotations/combined_homography_labels.jsonl`**: ~3,500 verified homography labels across BDD100K and Nexar (novel dataset contribution).
3. **`checkpoints/stage_c_best.pt`**: trained YOLO26 multi-task model with homography head.
4. **Ablation results**: 5-row table comparing baseline vs. each training stage.
5. **Updated `bev/run.py`**: pipeline integrated with the learned homography model.
6. **Qualitative comparisons**: before/after BEV output on `00434.mp4` and `00998.mp4`.
