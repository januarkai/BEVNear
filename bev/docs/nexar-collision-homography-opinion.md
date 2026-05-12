# Can Nexar Collision Data Improve Homography Accuracy?

## Short Answer

Yes, but only **indirectly** and mostly as a **weak auxiliary signal**.  
No, not as a strong primary supervision source for homography.

My opinion is:

- **Collision clips can help rank or regularize candidate homographies.**
- **Collision clips alone are not sufficient to learn accurate homography parameters.**
- If the goal is materially better BEV geometry, SOTA-style supervision based on **depth, calibration, lane correspondences, temporal consistency, or BEV labels** is much stronger than a binary or sparse collision event.

---

## Why the Idea Is Interesting

Your intuition is valid: if a tracked object actually collides with the ego vehicle, then near the collision moment the relative gap in the ground plane should approach zero in at least one physically meaningful sense.

That gives a real geometric cue:

- the final relative position cannot stay far away in BEV if contact really happens,
- the trajectory leading to impact should be physically plausible,
- object scale and longitudinal distance should not remain inconsistent with an imminent crash.

So the dataset does contain information related to geometry. The important question is whether that information is **dense and identifiable enough** to estimate a homography well.

My answer is: **partially, but weakly**.

---

## Why Collision Labels Are Weak Supervision for Homography

Homography estimation is a geometric problem. A road-plane homography must explain where image points on the road map into BEV coordinates. To constrain that mapping well, the training signal usually needs to say something about:

- road-plane correspondences,
- camera pose,
- vanishing point or horizon,
- lane geometry,
- metric depth or scale,
- temporal reprojection consistency.

Collision labels do not provide most of that.

### 1. The signal is sparse in time

The collision cue appears near the end of a clip, while the homography affects every frame. That makes the supervision similar to a sparse terminal reward.

From an optimization point of view, this is weak:

- thousands of visually different homographies can still lead to a final "small gap" outcome,
- the model receives little guidance on which part of the clip was geometrically wrong,
- the training signal does not say how to correct the mapping for non-collision frames.

### 2. "Zero gap" is ambiguous in image-to-BEV mapping

Even if a crash occurs, that does not uniquely determine the BEV transform.

Reasons:

- collision is between **vehicle bodies**, not object centroids,
- the relevant contact point may be front bumper, side panel, corner, or rear,
- ego and target dimensions are unknown or noisy,
- a side-swipe, rear-end, and angled merge all produce different geometry,
- the image may show heavy perspective distortion, motion blur, or partial occlusion at impact.

So a crash event does not imply a clean constraint like

$$
|x_{rel}| \to 0 \quad \text{and} \quad |y_{rel}| \to 0
$$

for the tracked box center. In many cases only the physical body surfaces contact, while the estimated box centers remain visibly separated.

### 3. The label is semantically rich but geometrically poor

"Collision happened" is valuable for risk prediction, but it is still a coarse event label. It tells you that motion was dangerous and ended badly. It does **not** directly tell you:

- the lane width,
- the camera pitch,
- the road plane orientation,
- the vanishing point,
- the metric scale.

Those are the variables homography actually needs.

### 4. Crash datasets are biased toward hard, noisy frames

Collision clips usually contain exactly the cases where homography is hardest:

- abrupt ego motion,
- braking pitch changes,
- object occlusions,
- severe viewpoint changes,
- intersections and merges,
- unusual road layouts,
- nighttime, rain, glare, motion blur.

That is useful for robustness benchmarking, but as direct supervision it is noisy and biased.

---

## Where Collision Data Can Still Help

This is the part where I think your idea has real value.

### 1. As a weak ranking signal for candidate homographies

Suppose you already have several candidate homographies per clip from:

- lane-based vanishing point estimation,
- horizon estimation,
- mask-based BEV warps,
- monocular depth priors,
- camera-pose priors.

Then collision clips can help choose among them.

Example principle:

- the better homography is the one under which the collision actor's final BEV path is most physically plausible,
- the impact time aligns with minimum BEV distance,
- lateral and longitudinal motion remain smooth before impact,
- estimated speeds and decelerations stay within realistic limits.

In that role, collision data is not the teacher of geometry, but a **consistency critic**.

### 2. As an auxiliary loss for scale sanity

If the BEV mapping says the crash actor is still 8 to 12 meters away at the annotated impact moment, the homography or scale is clearly wrong.

That can produce a useful weak loss such as:

$$
\mathcal{L}_{impact} = \min\big(d_{bev}(t_{impact}), \tau\big)
$$

where $d_{bev}(t_{impact})$ is BEV distance between ego footprint and impact actor footprint near the labeled crash time.

This is useful, but still only one scalar constraint near the end of the sequence.

### 3. As a hard-case validation set

This may be the most practical use in your current project.

If your pipeline works on ordinary driving videos but fails on hard crash clips, the Nexar crash dataset is a very good **stress test** for:

- homography stability,
- metric consistency,
- tracker persistence,
- near-miss prediction robustness,
- failure mode discovery.

For your current BEV pipeline, this is immediately useful.

### 4. As part of a multi-signal training setup

Collision supervision becomes more valuable when combined with stronger geometric signals:

- lane boundaries,
- optical flow,
- temporal reprojection,
- depth priors,
- camera intrinsics/extrinsics,
- map or BEV segmentation labels,
- IMU/GPS/vehicle speed if available.

In that combined setting, collision data can bias the model toward geometry that is not only visually consistent but also risk-consistent.

---

## Comparison to Stronger Supervision Used by SOTA

Below is the practical comparison.

### 1. Lift-Splat-Shoot

Lift-Splat-Shoot learns BEV representations by lifting image features into 3D frustums and splatting them into BEV, relying on calibrated camera geometry and dense downstream supervision in BEV.

What matters here is not the exact architecture, but the type of supervision:

- geometry is constrained throughout the scene,
- the signal is dense,
- the mapping is tied to camera projection structure,
- BEV errors are penalized everywhere, not only at crash endpoints.

Compared with that, collision labels are much weaker.

### 2. BEVDepth

BEVDepth improved BEV detection by using **explicit depth supervision** because geometry quality depends heavily on reliable depth.

That is directly relevant to your question. BEVDepth's lesson is:

- when geometry is weak, add a supervision signal that directly constrains geometry,
- depth is a strong signal because it is dense and frame-wide,
- explicit geometric supervision is more effective than indirect task labels.

Collision events are almost the opposite: sparse, delayed, and indirect.

### 3. Self-supervised monocular depth methods such as Monodepth2

Monodepth2 uses temporal photometric reprojection and motion consistency across adjacent frames. Again, the key idea is dense geometric supervision:

- every valid pixel can contribute to training,
- the signal is present in most frames,
- the model learns consistent scene structure over time.

Compared with that, a collision label acts like a sparse endpoint constraint. It is much less informative for recovering a stable road-plane mapping.

### 4. Classical road-plane and lane-based homography methods

Older and still effective approaches use:

- lane boundaries,
- vanishing point,
- horizon line,
- known lane width,
- camera height and pitch.

For your current setup, these cues are closer to the homography problem than collision labels. They directly describe the projective geometry of the road surface.

---

## What This Means for Your Current Pipeline

Your current BEV pipeline uses a very weak homography estimator:

- it takes the drivable-area mask,
- extracts extreme points,
- warps them to a rectangle.

This is fragile because the supervision is implicit and the assumptions are narrow.

If you add crash clips without changing the geometry model, I do **not** expect a large improvement in homography accuracy by itself.

Why:

- the current transform is not learned from a rich objective,
- the error source is often the wrong road quadrilateral,
- collision labels do not tell the model how to move those four source points correctly.

So for this repo specifically, collision data is more useful for:

- evaluating when the BEV becomes physically absurd,
- rejecting bad homographies,
- tuning a future confidence score,
- benchmarking safety relevance.

It is less useful as the main source of geometry supervision.

---

## My Recommendation

### Recommendation in one sentence

Use Nexar collision data as a **weak auxiliary signal and evaluation benchmark**, not as the main teacher for homography.

### Best-case use

If you want to exploit the dataset, the strongest practical design would be:

1. Estimate homography using a geometry-first method.
2. Add collision-based losses only as secondary constraints.
3. Use collision clips to reject solutions that are physically inconsistent near impact.

### Geometry-first signals I would trust more

In order of likely usefulness for your problem:

1. **Lane-based vanishing point and horizon estimation**.
2. **Known road-width priors with better lane selection**.
3. **Monocular depth prior fused with road segmentation**.
4. **Temporal reprojection consistency across video frames**.
5. **Manual or semi-automatic calibration on a small labeled subset**.
6. **Collision consistency as an auxiliary regularizer**.

---

## If You Still Want to Try It, What Would Be Scientifically Defensible?

A reasonable research formulation would be:

### Objective

Learn or select a homography $H$ that minimizes a combined loss

$$
\mathcal{L} = \lambda_1 \mathcal{L}_{lane} + \lambda_2 \mathcal{L}_{temporal} + \lambda_3 \mathcal{L}_{scale} + \lambda_4 \mathcal{L}_{impact}
$$

where:

- $\mathcal{L}_{lane}$ enforces lane parallelism and plausible road width in BEV,
- $\mathcal{L}_{temporal}$ enforces smooth motion after projection,
- $\mathcal{L}_{scale}$ uses object size or road-width priors,
- $\mathcal{L}_{impact}$ penalizes non-contact at labeled crash time.

This would make collision information one part of a geometry stack rather than the only signal.

That is the version I would consider publishable or at least technically credible.

---

## Final Opinion

Your idea is **good**, but it should be framed correctly.

- If the question is, "Can collision data alone teach accurate homography?" my answer is **mostly no**.
- If the question is, "Can collision data improve homography when combined with stronger geometric cues?" my answer is **yes, plausibly**.
- If the question is, "Is collision data more useful for evaluation and weak regularization than for direct calibration?" my answer is **definitely yes**.

So the value of the Nexar crash dataset is real, but not because impact clips directly reveal the road-plane transform. Its value is that they provide **high-stakes physical consistency checks** that can expose when a homography is geometrically wrong even if the visual overlay looks acceptable.

---

## Practical Bottom Line for This Project

If your goal is to improve the current pipeline in the most effective order, I would prioritize:

1. replacing the current mask-extremes homography with a geometry-aware estimator,
2. adding a homography confidence score,
3. using Nexar crash clips as a hard evaluation benchmark,
4. only then adding collision-based weak supervision as an auxiliary term.

That ordering is much closer to how SOTA systems improve geometry: first fix the projection model, then use task-level signals to refine it.