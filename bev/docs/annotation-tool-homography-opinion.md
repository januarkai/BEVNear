# Opinion: Homography Annotation Tool + Multi-Task YOLO Training

## What You Are Proposing

1. Build an **interactive annotation tool** that:
   - Runs the current YOLOPv2 + `compute_bev_homography()` pipeline,
   - Shows the BEV side by side with the original frame,
   - Lets a human **manually adjust** the homography parameters until the BEV looks correct,
   - Saves the adjusted parameters as explicit ground-truth labels.

2. Augment the **BDD100K dataset** with those labels and train a modified YOLO model (YOLO26 multi-task) that simultaneously outputs:
   - object detection,
   - drivable-area segmentation,
   - lane-line detection,
   - homography estimation (as a dedicated head).

---

## Short Verdict

This is the **strongest idea of the three** discussed so far.

| Idea | Supervision type | Supervision quality | Scalability |
|---|---|---|---|
| 1. Nexar collision only | Implicit, sparse, terminal | Weak | High |
| 2. BDD100K + Nexar multi-task | Implicit, dense (tasks) + weak terminal | Medium | High |
| **3. Annotation tool + BDD100K (this idea)** | **Explicit, direct, human-verified** | **Strong** | **Medium** |

The new approach produces **real ground-truth homography labels**. That is qualitatively different from the previous two ideas, which both relied on inferring geometry from secondary signals. Direct labels remove ambiguity, give the model an unambiguous target, and are the same strategy used by the best industrial perception systems.

---

## Why Explicit Homography Labels Are Fundamentally Stronger

Homography estimation is a **regression problem**. For regression tasks, the fastest path to accurate predictions is clean, dense, direct labels on the quantity you want to predict.

Compare the three supervision chains:

**Idea 1 (Nexar collision only)**:
```
crash_label → (somehow) → geometry_signal → (somehow) → homography
```
Two indirect hops. Very noisy.

**Idea 2 (multi-task + Nexar)**:
```
{det, seg, lane}_labels → implicit_geometry → refined_by_crash → homography
```
One indirect hop. Medium quality.

**Idea 3 (annotation tool)**:
```
human_verified_BEV → direct_H_label → homography
```
No hops. Highest quality.

The industrial analogy is clear. Waymo, nuScenes, and Argoverse all include **manually verified camera calibration** for precisely this reason. When you want a model to regress geometry, you give it geometry labels.

---

## What the Annotation Tool Should Look Like

The tool should be built to minimize annotation time per frame while producing consistent labels. Below is the recommended design.

### Interface layout

```
┌──────────────────────────────────┬─────────────────────────────────┐
│  Original frame                  │  BEV canvas (live update)       │
│  with overlay:                   │                                 │
│   - drivable area (green)        │  - projected road area (orange) │
│   - lane lines (red)             │  - projected lane lines (red)   │
│   - 4 source quad points         │  - projected vehicle boxes      │
│     (draggable handles)          │                                 │
│                                  │                                 │
│  [TL]●────────────────●[TR]      │  [road width: 7.0 m] [slider]  │
│       \              /           │  [camera height]    [slider]    │
│        \            /            │  [camera pitch]     [slider]    │
│  [BL]●──────────────●[BR]        │                                 │
└──────────────────────────────────┴─────────────────────────────────┘

  [Load next frame]  [Auto-estimate]  [Reset to auto]  [Save & Next]
```

### Parameters to expose

The four source quad points `(tl, tr, bl, br)` are the most intuitive to edit. They directly control what region of the image is "unwarped" onto the canvas.

Optionally expose:
- `road_width_m`: adjustable slider (2 m to 25 m), saves to calibration,
- `horizon_y`: drag the horizon line up/down to adjust perspective depth.

Avoid exposing the raw 3×3 H matrix. It has 8 degrees of freedom with no intuitive meaning to a human annotator.

### Annotation workflow

1. Tool loads a video frame (from BDD100K or Nexar).
2. It runs YOLOPv2 automatically to get da_mask and ll_mask.
3. It runs `compute_bev_homography()` to get an initial H estimate (the "auto" guess).
4. Both panels render. If the BEV looks correct, the annotator clicks **Save & Next**.
5. If not, the annotator drags the quad handles until the BEV lanes look parallel, straight, and correctly proportioned.
6. The tool saves the final label (see §below).

### What to save per frame

```json
{
  "frame_path": "bdd100k/images/00001.jpg",
  "auto_src_quad": [[x_tl, y_tl], [x_tr, y_tr], [x_br, y_br], [x_bl, y_bl]],
  "refined_src_quad": [[x_tl, y_tl], [x_tr, y_tr], [x_br, y_br], [x_bl, y_bl]],
  "H_matrix": [[h00, h01, h02], [h10, h11, h12], [h20, h21, h22]],
  "road_width_m": 7.0,
  "annotator_confidence": "high",
  "auto_was_correct": true
}
```

Saving both the `auto_src_quad` and `refined_src_quad` lets you:
- train the model to predict the refined version,
- study how much `compute_bev_homography()` was off on average,
- identify which scene types need the most correction.

---

## How Many Annotations Do You Need?

You do not need to annotate the entire BDD100K dataset.

### The fine-tuning argument

The multi-task tasks (detection, segmentation, lanes) will be trained on **all** of BDD100K as before. That is ~100K images with existing labels.

The homography head needs only a **smaller, cleaner subset** of explicit labels. Because the model shares the same encoder already trained on 100K images, the homography head can converge quickly on a small labeled subset.

My estimate:

| Dataset scale | Expected result |
|---|---|
| 200–500 annotated frames | Proof of concept; likely poor generalization |
| 1,000–3,000 frames | Reasonable generalization across common road types |
| 5,000–10,000 frames | Strong generalization; comparable to calibrated datasets |
| Full BDD100K (~100K) | Overkill; diminishing returns after 10K |

A target of **2,000–5,000 annotated BDD100K frames**, stratified across road types (highway, city, rural, multi-lane), should be achievable within a few weeks of annotation time at ~10–30 seconds per frame.

This is the effort estimate for a thesis project.

---

## Training Architecture

### The shared encoder argument

A key advantage of the annotation tool approach is that the homography head sits alongside three other task heads. All share the same backbone feature representation.

```
Input frame (H × W × 3)
      │
      ▼
Shared encoder (YOLO26 / CSPDarknet backbone)
      │
  ────┬─────────────────────────────┐
      │                             │
      ▼                             ▼
Detection head          Segmentation + lane heads
(existing BDD100K       (existing BDD100K labels)
 labels)
      │
      ▼
Homography head  ←── explicit labels from annotation tool
  Predicts one of:
   (a) 4 × 2 = 8 source quad coordinates  [simplest]
   (b) 3 × 3 H matrix (flattened to 8 dof)
   (c) camera parameters: pitch, yaw, height, fov
```

Option (a), predicting the 4 source quad points, is the simplest to implement and train. You already have the annotation tool saving those points, so the target is directly what a human verified visually.

### Loss for the homography head

```
L_hom = L_quad_regression(predicted_quad, annotated_quad)
      + λ_reproj · L_reprojection(H(pred_quad), H(annotated_quad), lane_points)
```

where:
- `L_quad_regression` is smooth L1 (Huber) loss on the 8 quad coordinates,
- `L_reprojection` optionally projects detected lane points through both homographies and penalizes BEV-space difference,
- `λ_reproj` is a small weight (0.1–0.3) to regularize the regression toward geometric plausibility.

The reprojection loss is optional but useful: it creates a "geometry tether" that forces the predicted quad to produce a geometrically consistent BEV even if the L1 quad loss is noisy.

### Total training loss

```
L = λ_det · L_det (detection, BDD100K labels)
  + λ_seg · L_seg (drivable-area, BDD100K labels)
  + λ_lane · L_lane (lane lines, BDD100K labels)
  + λ_hom · L_hom (homography, annotation-tool labels)
```

During stage 1, train without `L_hom` on full BDD100K.  
During stage 2, add `L_hom` on the annotated subset only (annotated frames in every mini-batch).

---

## Comparison with Previous Idea (BDD100K + Nexar Multi-Task)

| Dimension | Idea 2 (BDD100K + Nexar) | **Idea 3 (Annotation Tool)** |
|---|---|---|
| **Supervision quality** | Implicit (multi-task consistency + crash) | **Direct, explicit, human-verified** |
| **Label type** | No explicit homography labels | **Explicit H matrix / source quad** |
| **Coverage** | 100K BDD100K + N Nexar clips | 100K BDD100K tasks + ~2–5K annotated H labels |
| **Scalability** | High (no human annotation needed) | **Medium** (requires annotation effort) |
| **Annotation cost** | Near zero | ~2,000–5,000 frames × 10–30 s = 6–40 hours |
| **Training complexity** | High (loss balancing, domain shift) | **Lower** (direct regression target) |
| **Nexar required?** | Yes | No (Nexar is optional as validation) |
| **Expected accuracy** | 5–15% improvement over mask-extremes | **20–40% improvement** (rough estimate) |
| **Research novelty** | Dataset fusion + implicit geometry | **Semi-automatic geometry annotation pipeline** |
| **Main risk** | Collision supervision is still weak | Annotation is subjective / inconsistent |

### The key difference

Idea 2 asks the model to **figure out** the homography indirectly from task consistency. Idea 3 **shows** the model what the homography should look like.

In machine learning this distinction is fundamental. Supervised learning with direct labels almost always outperforms indirect or weakly supervised approaches at the same scale.

### Can you combine them?

Yes, and you should.

- Use the annotation tool to create ~2–5K explicit labels on BDD100K frames.
- Train the multi-task YOLO as in Idea 2 (all BDD100K tasks).
- Add the explicit homography labels from the annotation tool as direct supervision on the homography head.
- Optionally fine-tune with Nexar collision clips for robustness in extreme scenarios.

Combined: Idea 3 provides quality, Idea 2 provides coverage and stress-testing.

---

## What Makes This a Research Contribution

The annotation tool itself is a contribution, not just a preprocessing step.

### The SOTA comparison

Most public dashcam datasets (BDD100K, nuScenes, Argoverse, Waymo) include camera calibration in some form:
- nuScenes, Waymo, Argoverse: full intrinsics + extrinsics, many by lidar-camera calibration.
- BDD100K: **no per-frame homography labels**. Only detection, segmentation, and lane labels.

Your annotation tool bridges that gap: it adds homography labels to BDD100K **using the visual output of the BEV** as the quality criterion. No lidar, no target boards, no controlled environment.

That is closely related to:
- **HomographyNet** (DeTone et al., 2016): learned homography estimation by training on synthetic warped pairs. Does not use human annotation, but similar objective.
- **MSCSC / IPM calibration tools**: industrial tools for manual IPM parameter tuning, but not open-source or tied to a learning pipeline.
- **LabelFusion** and similar semi-automatic annotation pipelines: human-in-the-loop annotation for dense labels.

Your contribution is a **human-in-the-loop geometry annotation tool** that:
1. uses the pipeline's own predictions as a starting point (reducing annotation burden),
2. produces BEV-visual quality verification (annotator sees what the model will see),
3. generates direct regression targets for a multi-task model.

This is both practically useful and novel enough for a thesis chapter.

---

## Main Risks

### Risk 1: Annotation subjectivity

Different annotators may judge "good BEV" differently. If one person's "acceptable" is another person's "slightly off", the labels will be noisy.

**Mitigation**: define clear acceptance criteria:
- lane lines appear straight and parallel in BEV,
- road boundaries are correctly bounded,
- vehicle aspect ratios are plausible (not stretched or compressed),
- the road horizon is at the top of the BEV canvas.

Provide an annotation guideline document and use a second-pass consistency check on 10% of frames.

### Risk 2: Annotation bottleneck

If a frame has a severely wrong initial estimate, annotation takes longer.

**Mitigation**: pre-screen frames. Skip frames where `compute_bev_homography()` itself returns a `None` (mask too sparse). Also skip night frames and frames with extreme occlusion. Focus annotation effort on frames with clear road visibility.

### Risk 3: BDD100K bias

Your annotated subset may over-represent certain road types if BDD100K sampling is not stratified.

**Mitigation**: stratify annotation across road types. BDD100K includes city, highway, residential, tunnel, and wet-road sequences. Sample roughly equally across categories.

### Risk 4: Domain gap when running on new videos

If your annotated subset only covers BDD100K (US dashcam, mostly daylight), the model may fail on very different camera mounts or road types.

**Mitigation**: add ~100–200 annotations from Nexar clips to bridge the domain gap to Indonesian or other road types if needed.

---

## Implementation Path (for this project)

A rough build order if you decide to implement this:

### Phase 1: Build the annotation tool

- Use OpenCV + a simple GUI (tkinter or PyQt5 or a web UI such as Gradio).
- Left panel: original frame with 4 draggable handles overlay.
- Right panel: live BEV canvas that re-renders as handles are moved.
- BEV rendering: reuse `render_bev()` from `bev/pipeline/visualizer.py`.
- Save: write the quad points + H matrix to JSON.

### Phase 2: Annotate BDD100K frames

- Sample 2,000–5,000 frames from BDD100K.
- Run `compute_bev_homography()` as the initial guess.
- Annotate manually using the tool.
- Track annotation time per frame to estimate remaining effort.

### Phase 3: Train multi-task YOLO with homography head

- Base model: YOLO26 or YOLOv8 with CSPDarknet encoder.
- Stage 1: train on full BDD100K (det + seg + lane), no homography head.
- Stage 2: add homography head, train only on annotated subset with L_hom.
- Validation: compare BEV reprojection error vs. current mask-extremes method.

### Phase 4: Evaluate and optionally add Nexar

- Test on `00434.mp4`, `00998.mp4`, and held-out BDD100K frames.
- If collision robustness is needed, optionally fine-tune with Nexar clips.

---

## Final Opinion

**This is the right approach for building a reliable homography estimator.**

The annotation tool resolves the fundamental problem: the model needs labels for what it is trying to predict. Without labels, you can only hope that indirect signals are dense enough to constrain the geometry, which is fragile.

With the annotation tool you create real labels. The model trains on what a human has verified to be a correct BEV. That is principled, controllable, and improvable.

Compared with Idea 2 (BDD100K + Nexar multi-task), this approach:
- requires more upfront effort (annotation),
- but produces a more accurate and interpretable model,
- and generates a reusable labeled dataset (valuable artifact),
- and has lower training complexity (direct regression, no loss-balancing guesswork).

**Recommendation**: implement Idea 3 as the core strategy. Treat Idea 2's Nexar component as optional validation or robustness fine-tuning after the base model is working.

The annotation tool alone is a research contribution worth documenting.
