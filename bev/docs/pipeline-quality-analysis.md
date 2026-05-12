# Pipeline Quality Analysis — Why 00434.mp4 and 00998.mp4 Produce Poor Results

> **Note**: This is a diagnostic-only document. No code changes are made.

---

## 1. What "Bad Result" Looks Like (Observed Symptoms)

From the output screenshot, the right-panel BEV is clearly broken:

- The drivable area (orange) fills nearly the **entire BEV canvas** instead of being a road-shaped polygon.
- Lane lines (red) appear as **huge diagonal stripes** spanning the whole canvas, not as parallel lines converging to a vanishing point.
- Tracked vehicles appear crammed near the bottom-centre, with erratic IDs and wildly incorrect speeds.
- The near-miss risk values are meaningless because the geometric foundation is wrong.

---

## 2. Scene Characterisation (Correction)

| Video | Road type | Key challenge |
|---|---|---|
| `00998.mp4` | **Straight multi-lane road** (US-style boulevard, ~4–6 lanes) | Very wide road, mild perspective foreshortening |
| `00434.mp4` | Likely **intersection or very wide arterial** | Bloated drivable mask, non-trapezoid geometry |

The root causes differ between the two videos. Sections 3–4 below focus on the straight-road failure that affects `00998.mp4`.

---

## 3. Root Cause #1 — Wide Straight Road Collapses the Perspective Trapezoid (Primary Issue for 00998)

### How the homography is computed

`compute_bev_homography()` in `pipeline/geometry.py`:

1. Collects all non-zero pixels from the drivable-area mask (`ys, xs = np.where(da_mask > 0)`).
2. Picks a **bottom band** (bottom 10 % of road height) and extracts `bl = (xs.min, ys.max)`, `br = (xs.max, ys.max)`.
3. Picks a **top band** (top 15 % of road height) and extracts `tl = (xs.min, ys.min)`, `tr = (xs.max, ys.min)`.
4. Maps `[tl, tr, br, bl]` → a rectangle with 20 % side margins via `cv2.getPerspectiveTransform`.

### Why it fails for a wide, straight road

For a narrow two-lane road, the perspective trapezoid is strongly tapered:  
`top_width ≪ bottom_width` (the road narrows dramatically toward the horizon).

For a **wide multi-lane road** (~4–6 lanes visible, ~16–22 m across) the road barely narrows in the visible distance range. The mask is nearly **rectangular** — `top_width ≈ bottom_width`.

When a near-rectangle is warped to a rectangle the transform becomes close to an identity / uniform scale:

```
src (nearly rectangular)  →  dst (rectangle, 20% margins)
         ↑                           ↑
   almost no taper             no taper by design
```

**Result**: every pixel of the drivable mask projects to a position inside the canvas without foreshortening, so the **orange region fills the full BEV canvas**. Nothing is compressed toward the far end. The BEV looks like a flat top-down paint-fill rather than a perspective-corrected view.

### Why lane stripes appear huge

Lane lines are densely packed on a multi-lane road. With no perspective compression, they project as near-full-height vertical (or diagonal) stripes across the canvas instead of converging toward a vanishing point at the top. The cubic polynomial lane-fitting then draws these as large sweeping arcs.

---

## 4. Root Cause #2 — `road_width_m = 7.0` Is Wrong for a Wide Road

`BevMetricCalibration` derives the real-world scale as:

```python
m_per_px = road_width_m / (canvas_width * 0.6)
```

With the default `road_width_m = 7.0` (two-lane road, 2 × 3.5 m):

| Road type | Actual width | Default assumption | Error factor |
|---|---|---|---|
| Two-lane road | 7 m | 7 m | ×1.0 (correct) |
| Four-lane US boulevard | ~14 m | 7 m | ×2.0 |
| Six-lane US boulevard | ~21 m | 7 m | ×3.0 |

If `00998.mp4` shows a six-lane road, all reported distances are **3× too small**, speeds are **3× too slow**, and near-miss thresholds (which are in metres/second) fire against incorrect values.

---

## 5. Root Cause #3 — Homography Is Computed Only Once (First Frame)

In `run.py`:

```python
if homography is None or (dataset.mode == "video" and dataset.frame == 1):
    homography, scale_factor = compute_bev_homography(...)
```

The homography is **locked after frame 1** and never refreshed. If the first frame has:
- A truck or bus partially blocking the bottom of the road (shifts `bl`/`br` inward)
- A shadow stripe across the lane markings (splits the drivable mask)
- Any temporary occlusion of the near road edge

…then every subsequent frame inherits a bad transform with no recovery path.

---

## 6. Root Cause #4 — SORT Tracker Parameters Cause High ID Churn

`Sort(max_age=1, min_hits=3, iou_threshold=0.3)`:

| Parameter | Value | Consequence |
|---|---|---|
| `max_age=1` | Track dies after 1 missed detection | Any brief occlusion or missed NMS box kills the track permanently |
| `min_hits=3` | Track invisible for first 3 frames | Vehicles entering at speed are missed for ~3 frames |
| `iou_threshold=0.3` | Conservative | Small far-away boxes easily drop below 0.3 IoU → missed association |

On a multi-lane road with many vehicles at varying distances, small far-away boxes are common. **ID churn** means the Kalman velocity filter resets on every new ID → speed = 0 km/h for most objects at most times.

---

## 7. Root Cause #5 — Kalman Velocity Warm-Up Delay

The CA-Kalman (`[px, py, vx, vy, ax, ay]`) needs several frames to converge on a reliable velocity. With `max_age=1` most tracks die before convergence. The combined effect:

- Speed reads `0 km/h` for most objects.
- Near-miss predictor projects zero-velocity straight lines → `PoNM = 0.0` (SAFE) regardless of actual traffic behaviour.
- EMA smoothing (α = 0.35) further delays the response even when a track does survive long enough.

---

## 8. Root Cause #6 — YOLOPv2 Was Trained on Narrower Roads

YOLOPv2 was trained predominantly on **BDD100K** (US urban/highway, mostly 2–4 lane roads at ~dashcam FOV). For a 6-lane US boulevard:

- Lane-line detections include dashed skip lines between every lane, producing many more `ll_mask` blobs than the pipeline expects.
- The drivable-area head marks the full 6-lane floor uniformly, producing the wide near-rectangular mask described in §3.
- Both effects compound to produce the full-canvas BEV distortion.

---

## 9. Root Cause #7 — Intersection-Specific Failure (00434)

For `00434.mp4`, if it contains an intersection, there are additional failure modes:

- The drivable mask is a **large irregular blob** (not a trapezoid), covering crossing lanes, pedestrian zones, and painted medians.
- `tl`/`tr` (top-band extremes) can be **wider than** `bl`/`br` (bottom-band extremes) — an inverted trapezoid.
- `getPerspectiveTransform` on an inverted quad produces a **flipped / degenerate homography** that warps the entire image to a few canvas pixels or completely inverts the geometry.
- Intersection floor width can be 20–30 m, making `road_width_m=7.0` off by ×3–4.

---

## 10. Summary Table

| # | Root Cause | Impact | Affected |
|---|---|---|---|
| 1 | Wide road → near-rectangular mask → no perspective compression | Orange fills entire BEV canvas | `00998` |
| 2 | `road_width_m=7.0` wrong for wide road | All metric values ×2–3 off | Both |
| 3 | Homography frozen at frame 1 | Any bad first frame → bad entire video | Both |
| 4 | SORT `max_age=1` causes extreme ID churn | Speed permanently 0 km/h | Both |
| 5 | Kalman warm-up delay | PoNM = 0 regardless of real risk | Both |
| 6 | YOLOPv2 trained on narrower roads → too many lane blobs | Lane stripes fill BEV | `00998` |
| 7 | Intersection mask inverts the perspective quad | Degenerate / flipped homography | `00434` |

---

## 11. What Would Need to Change (Observation Only — No Code Changes Made)

1. **Homography method**: The extreme-pixel approach only works for a narrow-trapezoid mask. A real fix requires either (a) camera intrinsics + known road width + camera height/pitch to compute the homography analytically, or (b) the learning-based VPZ/horizon estimator from the original demo code that was replaced.

2. **Adaptive `road_width_m`**: The calibration prior should match the actual road. Wide US roads need 14–21 m. A manual `--road-width-m` flag exists but requires the user to know the road width.

3. **Homography validity check**: A simple sanity check — `top_width < bottom_width` and the quad is convex — would detect the degenerate case and suppress the BEV rather than render garbage.

4. **Tracker tuning for multi-lane roads**: `max_age` ≥ 5 and `min_hits` ≤ 1 would give the Kalman filter time to converge and tolerate brief occlusions.

5. **Per-frame homography update**: Re-computing the homography every N frames with a quality guard would recover from a bad frame-1 estimate.

---

## 12. Which Videos This Pipeline Was Designed For

The pipeline works best for:
- Narrow straight roads (1–2 lanes) with a clear perspective taper in the drivable mask.
- Camera mounted roughly front-facing at ~1–1.5 m height (typical dashcam).
- Road width close to 7 m (the calibration default).
- Relatively clear weather and low-to-moderate traffic density.

`00998.mp4` (wide straight road) and `00434.mp4` (likely wide arterial or intersection) both deviate from the narrow-road assumption that `compute_bev_homography()` implicitly requires.
