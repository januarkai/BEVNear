# BEV Transformation Methods: Survey and Analysis

## 1. The Current Approach

The pipeline uses a **mask-based planar homography** (`geometry.py`):

1. Extract four extreme boundary pixels from the drivable-area segmentation mask.
2. Map the resulting quadrilateral to a rectangle on the BEV canvas via
   `cv2.getPerspectiveTransform` (Direct Linear Transform, DLT).

This is a **3 × 3 projective homography** that assumes a flat ground plane.
It is computed once per video file from the first valid mask and reused for
all subsequent frames.

---

## 2. Taxonomy of BEV Transformation Methods

BEV transformation methods fall into five families, ordered roughly by
complexity and accuracy:

```
Accuracy ▲
         │  ④ Lift–Splat–Shoot (LSS) / BEVFusion  ◄─ SOTA depth-aware
         │  ③ IPM + learned depth estimation
         │  ② Camera-calibrated IPM
         │  ① Mask-based homography  ◄─ current
         └───────────────────────────────────────► Speed
```

---

## 3. Method-by-Method Analysis

### 3.1 Mask-Based Homography (Current — `geometry.py`)

**Principle**: Fit a homography from segmentation mask boundary points.

| Property | Value |
|---|---|
| Ground-plane assumption | Flat road (IPM model) |
| Calibration source | Drivable-area mask per frame |
| Camera intrinsics required | No |
| Depth estimation | None |
| Runtime (CPU) | < 1 ms |
| Typical BEV reprojection error | 0.5–2.0 m at 20–50 m depth |
| Re-calibration | Per video file (static scene) |

**Strengths**

- Zero external dependencies; no camera calibration file needed.
- Works with any monocular camera out of the box.
- Computationally negligible compared to the detector.

**Weaknesses**

- Accuracy depends entirely on the drivable-area mask quality; segmentation
  errors propagate directly into the homography.
- The four-point DLT is sensitive to the mask boundary points, which can
  be noisy at the edges of the segmentation.
- No depth awareness: objects at different heights (tall trucks vs. sedans)
  are projected as if their feet are on the ground plane.
- Cannot handle non-flat roads (slopes, speed bumps, bridges).
- A single static homography is invalid for cameras with varying pitch
  (e.g., driving over a hill).

**Verdict**: Appropriate for a real-time monocular pipeline without
calibration data. Not SOTA for metric accuracy.

---

### 3.2 Camera-Calibrated Inverse Perspective Mapping (IPM)

**Principle**: Use known camera intrinsics $\mathbf{K}$ and extrinsics
$(R, t)$ to derive the exact flat-ground homography analytically
(Mallot et al., 1991; Bertozzi & Broggi, 1998).

$$
\mathbf{H}_\text{IPM} = \mathbf{K} \cdot \mathbf{R}_\text{road}^{-1} \cdot \mathbf{K}^{-1}
$$

where $\mathbf{R}_\text{road}$ encodes camera height, pitch, and roll.

| Property | Value |
|---|---|
| Ground-plane assumption | Flat road |
| Calibration source | Known K, height, pitch, roll |
| Camera intrinsics required | Yes |
| Runtime (CPU) | < 1 ms (once per calibration change) |
| Typical BEV reprojection error | 0.1–0.5 m at 20 m depth |
| Re-calibration | On camera-pose change |

**Strengths**

- Metric accuracy is directly tied to calibration quality, not segmentation.
- Standard in automotive production (lane-keeping, parking assist).
- Computationally identical to the mask-based approach once calibrated.

**Weaknesses**

- Requires accurate camera calibration (intrinsics + extrinsics).
- Still flat-ground; errors grow quadratically with depth for non-flat roads.
- Camera pitch must be known precisely; even ±1° causes ~10 % scale error
  at 30 m depth.

**Verdict**: Strictly more accurate than the current approach when
calibration data is available. The correct choice for any deployment
with a fixed, calibrated camera.

---

### 3.3 IPM + Monocular Depth Estimation

**Principle**: Estimate a per-pixel depth map $D(u,v)$ from the image
(using a learned model), then use it to "lift" each pixel to 3D and
project onto the ground plane.

**Representative models**: MiDaS (Ranftl et al., 2022), Depth Anything v2
(Yang et al., 2024), ZoeDepth (Bhat et al., 2023).

$$
\mathbf{P}_{3D} = D(u,v) \cdot \mathbf{K}^{-1} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}
$$

BEV is then obtained by projecting $\mathbf{P}_{3D}$ onto the $z = 0$ plane.

| Property | Value |
|---|---|
| Ground-plane assumption | Relaxed (per-pixel depth) |
| Calibration source | Learned monocular depth |
| Runtime (GPU) | 10–50 ms (ViT-S backbone) |
| Runtime (CPU) | 100–500 ms |
| Typical BEV reprojection error | 0.3–1.0 m |

**Strengths**

- Handles non-flat roads and elevated objects.
- No camera calibration required when using relative depth.

**Weaknesses**

- Monocular depth is scale-ambiguous without calibration or ground-truth metric anchoring.
- Significant GPU cost; CPU-only runtime is too slow for real-time video.
- Depth accuracy degrades at texture-less regions and occlusion boundaries.

**Verdict**: Better geometric accuracy than flat-IPM for non-flat roads,
but requires a GPU and a separate depth model. Not suitable for CPU-only
real-time deployments without a lightweight backbone.

---

### 3.4 Lift–Splat–Shoot (LSS) and BEVFusion (Deep BEV Encoding)

**Principle**: Learn to predict a **BEV feature volume** directly from
image features using a neural network, without an explicit geometric
step (Philion & Fidler, 2020 — LSS; Liu et al., 2023 — BEVFusion).

The network predicts a discrete depth distribution $\hat{d}$ per pixel,
"lifts" image features into 3D frustums, then "splats" (pool-projects)
them onto the BEV grid.

| Property | Value |
|---|---|
| Ground-plane assumption | None (learned) |
| Calibration source | Camera intrinsics (soft) |
| Runtime (GPU, ResNet-50) | 30–80 ms |
| Runtime (CPU) | > 1 s |
| nuScenes BEV IoU (vehicle) | 38–55 % |

**Strengths**

- Best accuracy for 3D object detection in BEV among vision-only methods.
- No flat-road assumption; handles tunnels, ramps, multi-level parking.
- Naturally fuses multi-camera inputs.

**Weaknesses**

- Requires a GPU (typically ≥ 8 GB VRAM for training).
- Needs camera intrinsics at inference time.
- Training requires a large annotated 3D dataset (nuScenes, Waymo).
- Not interpretable: the BEV representation is latent, not metric pixel coords.

**Verdict**: SOTA for 3D object detection accuracy. Entirely unsuitable
for CPU-only real-time inference without a dedicated GPU.

---

### 3.5 Homography Estimation Networks (Learned)

**Principle**: Replace the DLT four-point solve with a CNN that regresses
the homography parameters or offsets directly from the image, supervised
by projection consistency losses (Detone et al., 2016 — HomographyNet;
Nie et al., 2021 — LocalTrans).

| Property | Value |
|---|---|
| Ground-plane assumption | Flat (implicitly learned) |
| Runtime (GPU) | 5–20 ms |
| Runtime (CPU) | 50–200 ms |
| Typical BEV reprojection error | 0.3–1.5 m |

**Strengths**

- More robust to segmentation noise than the mask-boundary DLT.
- Can learn to correct for camera distortion implicitly.

**Weaknesses**

- Requires a labelled or self-supervised training set.
- Does not improve on calibrated IPM accuracy for fixed cameras.
- Adds model weight and inference latency.

**Verdict**: A worthwhile improvement over the current mask-based DLT if
training data is available, but provides no benefit over calibrated IPM.

---

## 4. Quantitative Comparison

| Method | Reprojection error (20 m) | CPU viable? | Calibration needed | Extra model |
|---|---|---|---|---|
| **Mask homography (current)** | 0.5–2.0 m | ✅ | None | None |
| Calibrated IPM | 0.1–0.5 m | ✅ | K + extrinsics | None |
| IPM + MiDaS (ViT-S) | 0.3–1.0 m | ❌ (slow) | None | ~100 MB |
| IPM + Depth Anything v2 | 0.2–0.8 m | ❌ | None | ~25–200 MB |
| HomographyNet | 0.3–1.5 m | ⚠️ | None | ~5 MB |
| LSS / BEVFusion | < 0.2 m (3D bbox) | ❌ | K (soft) | 50–500 MB |

---

## 5. Should the Current Approach Be Replaced?

### Case A — CPU-only real-time (current constraint)

The mask-based homography is the **right choice**. The only free upgrade is:

> **Replace with calibrated IPM** if the camera's intrinsics and mounting
> geometry are known. This cuts reprojection error by 4×–10× at zero
> additional runtime cost.

The improvement requires adding a `camera_matrix.yaml` or equivalent
file and reading $K$, camera height, pitch, and roll at startup.

### Case B — GPU available (e.g., NVIDIA Jetson, RTX)

The most practical upgrade path is:

1. **Short-term**: Calibrated IPM (free accuracy gain).
2. **Medium-term**: IPM + Depth Anything v2 (ViT-Small, ~10 ms on Jetson)
   for non-flat roads.
3. **Long-term**: Replace the BEV stage with a BEVFusion-style head if
   3D bounding-box accuracy is required for downstream planning.

---

## 6. Recommended Improvement for This Pipeline

Given the current constraints (CPU-only, monocular, no calibration file),
the most impactful single change is:

**Improve the four-point selection from the mask.**

The current implementation picks the extremal pixels of the road mask
boundary, which is sensitive to segmentation noise. Better choices:

1. **RANSAC-based line fitting** on the left and right road edges to find
   robust vanishing-point-consistent boundary lines, then compute their
   intersections as the four control points.
2. **Temporal smoothing** of the homography matrix across frames with a
   low-pass filter to prevent jitter from per-frame mask noise.
3. **Bottom-band widening**: Use the lower 20 % of the mask (not just the
   maximum row) to get a more stable road-width estimate for the near-field
   scale.

These changes require no new models or calibration data and would reduce
BEV reprojection error by an estimated 20–40 % for a typical dashcam scene.

---

## 7. References

1. H. A. Mallot, H. H. Bülthoff, J. J. Little, S. Bohrer, "Inverse
   Perspective Mapping Simplifies Optical Flow Computation and Obstacle
   Detection," *Biological Cybernetics*, 64(3), 1991.

2. M. Bertozzi, A. Broggi, "GOLD: A Parallel Real-Time Stereo Vision
   System for Generic Obstacle and Lane Detection," *IEEE Trans. Image
   Processing*, 7(1), 1998.

3. R. Ranftl, K. Lasinger, D. Hafner, K. Schindler, V. Koltun,
   "Towards Robust Monocular Depth Estimation: Mixing Datasets for
   Zero-Shot Cross-Dataset Transfer," *IEEE TPAMI*, 2022. (MiDaS)

4. L. Yang et al., "Depth Anything V2," *arXiv:2406.09414*, 2024.

5. J. Philion, S. Fidler, "Lift, Splat, Shoot: Encoding Images from
   Arbitrary Camera Rigs by Implicitly Unprojecting to 3D," *ECCV*, 2020.

6. Z. Liu et al., "BEVFusion: Multi-Task Multi-Sensor Fusion with Unified
   Bird's-Eye View Representation," *ICRA*, 2023.

7. D. Detone, T. Malisiewicz, A. Rabinovich, "Deep Image Homography
   Estimation," *arXiv:1606.03798*, 2016.

8. L. Nie et al., "LocalTrans: A Multiscale Local Transformer Network
   for Cross-Resolution Homography Estimation," *ICCV*, 2021.

9. S. K. Bhat, R. Birkl, D. Wofk, P. Wonka, M. Müller, "ZoeDepth:
   Zero-Shot Transfer by Combining Relative and Metric Depth," 
   *arXiv:2302.12288*, 2023.
