# YOLO26 Training Strategy For Original Demo Parity

## Goal

The original demo in `previous/Source Code - Demo` is not a plain object detector. It combines:

1. vehicle detection
2. drivable-area segmentation
3. lane-line segmentation
4. camera-geometry estimation for horizon line and vertical vanishing point

If you want a YOLO26-based replacement to behave like the original project, you should train for parity with those outputs, not just for detection.

## What The Original System Actually Outputs

From the current code path in `previous/Source Code - Demo/demo.py`:

- the PyTorch model outputs detections, drivable-area logits, and lane-line logits
- a separate TensorFlow model outputs camera-geometry cues used to build the BEV homography

So there are really two parity targets:

### Target A: YOLO branch parity

Your YOLO26 model should output:

- vehicle detections
- drivable-area mask
- lane-line mask

### Target B: Full demo parity

The full pipeline should output:

- vehicle detections
- drivable-area mask
- lane-line mask
- horizon-line estimate
- vertical-vanishing-point estimate

## Recommended Strategy

The lowest-risk path is:

1. train YOLO26 to match the original YOLOPv2 branch first
2. keep camera geometry as a separate module during the first migration
3. only after segmentation parity is stable, decide whether to fold geometry into YOLO26

This is the right sequence because the original TensorFlow geometry model is independent from the detection and segmentation branch. Trying to replace everything in one training cycle makes debugging much harder.

## Real-Time Objective

If real-time or near-real-time inference is part of the objective, then the model should be designed around an explicit latency budget from the beginning.

Recommended way to think about it:

1. define the target hardware first
2. define a realistic frame-rate target on that hardware
3. design the training and architecture around that budget

### Practical FPS targets

Use these as planning targets, not guarantees:

- `>= 25 FPS` for real-time video playback feel
- `15 to 25 FPS` for near-real-time interactive inference
- `< 15 FPS` only if accuracy is clearly more important than responsiveness

### What to measure

Do not optimize only model forward time.

For this project, the true end-to-end latency includes:

- frame decode
- resize and normalization
- model inference
- detection post-processing
- drivable-area and lane-line post-processing
- homography estimation or geometry inference
- BEV warping and rendering
- video encode or display

Your training strategy should therefore aim to protect total pipeline latency, not only network FLOPs.

## Recommended Architecture

Start from a YOLO26 segmentation checkpoint, not a detection checkpoint.

Use a shared YOLO26 backbone and neck, then add task-specific heads:

1. detection head for vehicles
2. binary semantic head for drivable area
3. binary semantic head for lane lines
4. optional geometry head for horizon and vanishing-point prediction

### Important design choice

Do not rely on the standard Ultralytics instance-segmentation head alone if your target is the original demo behavior.

Why:

- Ultralytics `-seg` models are built for instance masks
- the original demo needs scene-level semantic masks for road and lane structure
- drivable area and lane lines are better represented as dedicated semantic outputs

The most practical architecture is therefore a multi-task YOLO26 fork with:

- normal detection output
- one semantic segmentation head for drivable area
- one semantic segmentation head for lane lines

If real-time inference is important, keep those segmentation heads lightweight:

- use shared upsampling blocks where possible
- predict at reduced resolution and upsample later
- avoid heavy mask decoders designed for instance segmentation quality benchmarks
- keep the geometry head very small if you add it

If you want exact single-model parity with the full original demo, add a small geometry regression head on top of the shared backbone features.

## Real-Time Architecture Recommendation

If your actual deployment target is real-time, the best architecture is usually not the most elegant one.

Recommended order of preference:

### Option 1: Best practical balance

- YOLO26 backbone and neck
- detection head
- drivable-area semantic head
- lane-line semantic head
- geometry kept separate or derived from masks

This is the best starting point for real-time parity because geometry prediction is often cheaper to keep outside the main detector than to force into a larger multi-task head.

### Option 2: Single-model near-real-time

- YOLO26 backbone and neck
- detection head
- drivable-area head
- lane-line head
- tiny pooled-feature geometry regression head

Use this only after Option 1 is already working. Otherwise you risk spending model capacity on geometry before the masks are stable.

### Option 3: Full parity without speed priority

- YOLO26 backbone and neck
- detection head
- drivable-area head
- lane-line head
- larger geometry head

This is the highest-risk path for real-time goals and should not be your default.

## Output Format Recommendation

If your goal is easy integration with the old code or its replacement, aim for semantic compatibility, not raw tensor-shape imitation.

Recommended output contract:

```python
{
    "detections": ...,
    "drivable_area": ...,
    "lane_lines": ...,
    "horizon_line": ...,      # optional
    "vertical_vp": ...,       # optional
}
```

This is better than forcing YOLO26 to mimic YOLOPv2 internals like `[pred, anchor_grid], seg, ll`.

## Dataset Strategy

You need training data for all target outputs. That means one frame should ideally have:

- vehicle boxes
- drivable-area mask
- lane-line mask
- optional geometry labels

### Recommended data sources by task

For vehicle detection:

- BDD100K detection
- COCO vehicle classes for warm-up only
- your own domain data if camera placement differs from public datasets

For drivable-area segmentation:

- BDD100K drivable-area annotations
- Mapillary Vistas if label remapping is manageable
- self-collected road-scene masks if your camera domain is narrow

For lane-line segmentation:

- BDD100K lane annotations
- CULane
- TuSimple
- LLAMAS

For geometry supervision:

- CARLA synthetic data if you can export camera pose, horizon, and vanishing point
- any real dataset with known calibration and camera pose
- labels derived from calibration metadata if available

### Strong recommendation

Do not mix datasets blindly.

You should build a unified training schema where each image is mapped into the same internal target set:

- detection targets
- drivable binary mask
- lane binary mask
- geometry targets when present

Missing labels for some tasks are acceptable, but your training loop must mask those losses out per sample.

## Label Definition Strategy

Define the outputs as follows:

### Detection

- train only the classes you actually use in BEV projection
- if the demo only needs road actors, collapse labels to `car`, `bus`, `truck`, `motorcycle`, `bicycle` as needed
- keep the class set smaller than COCO if your downstream logic does not need all 80 classes

### Drivable area

- use a binary mask: drivable or non-drivable
- include the region that should form the BEV road canvas, not sidewalks or unrelated surfaces

### Lane lines

- use a binary mask for lane markings
- preserve thin structures carefully during annotation conversion
- avoid over-thickening labels during preprocessing, because that changes the geometry behavior later

### Geometry

You have two realistic options:

1. direct regression of normalized horizon-line parameters and vertical-vanishing-point coordinates
2. a classification/binning formulation similar to the old TensorFlow model

Recommendation:

- use direct regression if you are building a new training pipeline from scratch
- keep the old discretized formulation only if exact backward compatibility matters more than implementation simplicity

## Training Phases

### Phase 1: Backbone warm start

Initialize from an official YOLO26 checkpoint such as `yolo26n.pt` or `yolo26s.pt`.

If you already have a YOLO26 segmentation checkpoint, that is even better for the segmentation branches.

Objective of this phase:

- retain strong generic detection features
- avoid training the whole model from random initialization

### Phase 2: Detection plus road-scene segmentation

Train detection, drivable-area segmentation, and lane-line segmentation together.

This should be your first serious milestone.

Success criteria:

- vehicle detection quality is acceptable in your domain
- drivable mask is stable enough to support BEV homography
- lane mask is stable enough to project lane structure into BEV
- latency remains within the intended deployment budget on validation hardware

Do not add the geometry head yet unless you already have reliable geometry labels.

### Phase 3: Domain fine-tuning

Fine-tune on the camera domain that matches the original demo:

- mounting height
- focal length range
- field of view
- road type
- weather and time-of-day distribution

This phase matters a lot because BEV quality is very sensitive to camera domain mismatch.

### Phase 4: Geometry head training

Once the segmentation outputs are stable, add the geometry head.

Train it on:

- shared backbone features
- optionally mid-level neck features
- optionally ROI-aware pooled features from the road region

Keep the loss weight modest at first so it does not destabilize the segmentation heads.

### Phase 5: Joint fine-tuning

Run a final multi-task fine-tune where all heads are trained together with conservative learning rates.

At this point, tune loss balance and evaluate end-to-end BEV quality, not only per-head metrics.

### Phase 6: Speed recovery pass

Before you freeze the design, run a speed-oriented fine-tuning pass.

This phase is where you:

- reduce image size if accuracy allows it
- simplify segmentation decoders if they are too expensive
- prune unused classes
- test FP16 or INT8 deployment candidates
- compare `yolo26n` and `yolo26s` under the same output heads

For a real-time objective, this phase is mandatory.

## Loss Strategy

Use a combined multi-task loss:

$$
L = \lambda_{det} L_{det} + \lambda_{drive} L_{drive} + \lambda_{lane} L_{lane} + \lambda_{geo} L_{geo}
$$

### Recommended starting losses

For detection:

- standard YOLO26 detection loss

For drivable area:

- binary cross-entropy plus Dice loss

For lane lines:

- binary cross-entropy or focal loss plus Dice or Tversky loss

Lane labels are thin and sparse, so plain BCE alone is usually not enough.

For geometry:

- smooth L1 or Huber loss for direct regression
- cross-entropy if you use a discretized binning formulation

### Reasonable starting weights

Start with something like:

- `lambda_det = 1.0`
- `lambda_drive = 1.0`
- `lambda_lane = 2.0`
- `lambda_geo = 0.3` to `0.5`

Then rebalance based on validation failure modes.

If lane quality collapses, increase the lane loss weight before touching the rest.

If latency collapses, reduce head complexity before increasing model size.

## Augmentation Strategy

Use augmentations that preserve road geometry.

Good augmentations:

- brightness and contrast changes
- shadows, rain, blur, and compression artifacts
- mild scaling and translation
- limited horizontal flip only if lane semantics remain valid for your label convention

Use caution with:

- large rotations
- aggressive perspective warp
- random crops that remove too much of the road region

These can damage horizon and lane geometry supervision.

For real-time deployment, also avoid training habits that force costly inference-time post-processing later. If a label convention requires heavy cleanup at inference, fix the labels or the head design instead.

## Validation Strategy

Do not validate only on detection mAP.

You need task-level and pipeline-level validation.

### Detection metrics

- mAP for vehicle classes
- precision and recall under your actual confidence threshold range

### Drivable-area metrics

- IoU or mIoU
- boundary quality near road edges

### Lane metrics

- F1 score or IoU for lane pixels
- centerline stability after thinning or curve fitting

### Geometry metrics

- horizon-line error
- vanishing-point pixel error
- roll and pitch estimation error if you derive them

### End-to-end BEV metrics

- projected vehicle localization stability
- projected lane continuity
- BEV road-mask overlap with reference if you have it
- end-to-end FPS on target hardware
- per-stage latency breakdown

This last category is important because a model can look fine on per-task metrics and still produce poor BEV geometry.

### Required latency reporting

For every serious checkpoint, log:

- model input size
- detection latency
- segmentation latency
- geometry latency
- BEV rendering latency
- total frame time
- achieved FPS

Without this, you are not training toward a real-time objective. You are only hoping for one.

## Recommended Two-Track Plan

If your main goal is to replace the old system with minimum risk, use this plan.

### Track 1: Practical replacement

Train YOLO26 for:

- vehicle detection
- drivable-area segmentation
- lane-line segmentation

Keep camera geometry as a separate module during this stage.

This gives you the fastest path to parity with the original YOLO branch.

It is also the best track if real-time inference is a hard requirement.

### Track 2: Full single-model replacement

After Track 1 works, extend the model with a geometry head for:

- horizon line
- vertical vanishing point

This is the right moment to move from two deep-learning models to one deep-learning model.

## Practical Recommendation On Model Size

Use:

- `yolo26s` as the default starting point if you want a balance of speed and capacity
- `yolo26n` if real-time is the top priority and your lane head remains accurate enough
- `yolo26m` only if you have enough data and GPU budget to justify the larger model

For this task, too-small models often struggle more with lane quality than with vehicle detection.

### Real-time recommendation

If the goal is real-time or near-real-time, start with:

1. `yolo26n` for a first speed baseline
2. `yolo26s` for the likely best production compromise

Do not start from `yolo26m` unless you already know the smaller variants cannot maintain lane quality in your domain.

## Input Size Recommendation For Speed

For this specific use case, input size is one of the biggest levers.

Recommended order:

1. start experiments at `640`
2. test `576` and `512` for speed recovery
3. only keep `640` if lane quality degrades too much below it

Lane-line quality is usually the first thing that breaks when the image gets too small, so validate lane continuity carefully before locking the faster size.

## Real-Time Training Tricks

If speed is a real product requirement, use these deliberately:

### Distillation

Train a smaller real-time model using a larger teacher model for:

- detection logits
- drivable-area mask targets
- lane-line mask targets

This is one of the safest ways to recover speed without giving up too much lane quality.

### Progressive resolution training

Train at higher resolution first, then fine-tune the smaller deployment resolution.

This often preserves more lane quality than training only at the smallest size.

### Quantization-aware planning

If you expect INT8 deployment, test export and quantization early. Do not wait until the end of the project.

Lane outputs can degrade more sharply than detection under quantization, so you need to see that early.

### Structured pruning

Only prune after you have a stable baseline. Do not prune while still debugging the task heads.

## Deployment Recommendation

Before export, make sure your trained model exposes a stable inference interface.

Recommended forward output for deployment:

- detection tensor
- drivable-area logits or mask
- lane-line logits or mask
- optional geometry vector

Export only after this interface is fixed. Otherwise you will end up retraining around deployment quirks.

### Real-time deployment recommendation

For real-time or near-real-time use, prefer this deployment order:

1. PyTorch FP16 benchmark if using GPU
2. ONNX benchmark
3. TensorRT or OpenVINO benchmark depending on your hardware
4. INT8 only after you have confirmed the lane output survives quantization

Also keep these deployment rules:

- use batch size `1`
- avoid Python-heavy post-processing in the hot path
- avoid per-instance mask logic if your target is scene-level segmentation
- cache anything that does not need recomputation every frame
- if camera pose is fixed, do not recompute expensive geometry every frame unless necessary

## Recommended Real-Time Milestone Plan

If speed is important, your milestones should be:

1. get detection plus road and lane heads working at all
2. hit near-real-time with `yolo26n` or `yolo26s`
3. confirm BEV quality is still usable
4. only then consider adding a geometry head

This order matters because adding the geometry head too early can make you miss the latency target before you even know whether the road and lane heads are good enough.

## What I Would Do In Practice

If I had to build this migration with the least wasted effort, I would do this:

1. fork YOLO26 and add two semantic heads: drivable area and lane lines
2. initialize from an official YOLO26 checkpoint
3. train detection plus the two semantic tasks first
4. benchmark FPS on the real deployment hardware early
5. validate BEV quality with the existing geometry module still in place
6. only then add a geometry regression head if single-model parity is still required

That sequence gets you useful progress quickly and keeps failure diagnosis local.

## Bottom Line

To make YOLO26 behave like the original demo, you should not train it as a standard public Ultralytics detect or instance-segmentation model.

You should train a custom multi-task YOLO26 with at least:

- vehicle detection
- drivable-area semantic segmentation
- lane-line semantic segmentation

And if you want full single-model parity with the original end-to-end behavior, add:

- horizon-line prediction
- vertical-vanishing-point prediction

The best migration order is:

1. match the original YOLO branch first
2. then decide whether to absorb the geometry branch into YOLO26

If real-time is a hard requirement, add one more rule:

3. do not promote any architecture that misses the end-to-end FPS target, even if its offline metrics are better