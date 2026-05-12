# Source Code - Demo

## Overview

`previous/Source Code - Demo` is an inference-only road-scene visualization pipeline that combines three tasks:

1. Vehicle detection with a TorchScript YOLOPv2 model.
2. Drivable-area and lane-line segmentation from the same YOLOPv2 forward pass.
3. Camera geometry estimation with a TensorFlow v1-style CNN to project detections and lane lines into a bird's-eye-view canvas.

The output is a stitched visualization: the original frame on the left and the projected bird's-eye-view map on the right.

## Main Entry Point

- `demo.py`: orchestrates model loading, frame iteration, segmentation, tracking, homography generation, and result export.
- `utils/utils.py`: provides YOLOPv2 helpers, image/video loading, segmentation-mask extraction, birds-eye-view math helpers, and the SORT tracker.
- `utils/nets/`: contains the TensorFlow CNN backbones used for horizon-line and vertical-vanishing-point estimation.

## What the Pipeline Does

### 1. Input loading

`LoadImages` accepts:

- a single image file
- a single video file
- a directory of media files
- a glob pattern

Supported image formats include `jpg`, `png`, `bmp`, `tif`, and related formats. Supported video formats include `mp4`, `avi`, `mov`, `mkv`, and related formats.

Every input frame is resized to `1280x720`, then letterboxed for YOLOPv2 inference.

### 2. Joint detection and segmentation

`demo.py` loads `data/weights/yolopv2.pt` via `torch.jit.load`, so the weight file must be a TorchScript model.

Each forward pass returns:

- object detections
- drivable-area segmentation
- lane-line segmentation

The detections go through non-max suppression. The two segmentation outputs are converted into binary masks and resized back to frame resolution.

### 3. Camera geometry estimation

On the first frame of an image run, or the first frame of a video, the script runs a second model to estimate:

- the horizon line
- the vertical vanishing point

This CNN can use one of two backbones:

- `inception-v4` (default)
- `vgg-16`

Those predictions are combined with the segmented road region to compute a perspective transform that approximates a top-down road view.

### 4. Tracking and projection

Vehicle detections are passed through SORT tracking so the projected markers keep consistent IDs across frames.

The script then projects:

- tracked vehicle centers
- fitted lane-line points
- the drivable-area mask

into the new bird's-eye-view canvas.

### 5. Visualization and export

The final result is a horizontal concatenation of:

- the original frame
- the bird's-eye-view rendering

Outputs are saved in the same directory as the source media with the pattern `result_<original_name>`.

## Bundled Assets

### Example inputs

- `test/example6.png`
- `test/01104.mp4`
- example outputs are already present as `test/result_example6.png` and `test/result_01104.mp4`

### Detection model

- `data/weights/yolopv2.pt`
- `data/weights/model.txt` points to the original YOLOPv2 release URL

### Camera-geometry CNN assets

- `data/cnn_parameters/carlavp_label_to_horvpz_fov_pitch.npz`
- `data/cnn_parameters/carlavp-299x299_label_to_horvpz_fov_pitch.npz`
- `data/saved_models/incp4/model.ckpt-17721.*`
- `data/saved_models/vgg16/model.ckpt-20227.*`

Note: the `vgg16` folder appears incomplete in the current snapshot. Its checkpoint metadata references external absolute training paths, and the matching `.data` checkpoint shard for `model.ckpt-20227` is not present beside the `.index` and `.meta` files.

### Miscellaneous project data

- `data/demo/` contains reference images and GIFs
- `data/log/results.txt` appears to be a YOLOPv2 training log and is not used by `demo.py`

## External Code Lineage

The code explicitly reuses or adapts pieces from these projects:

- YOLOPv2 for detection and segmentation utilities
- `birds-eye-view` for horizon and vanishing-point geometry helpers
- SORT for object tracking

This is visible from inline comments and helper structure in `utils/utils.py`.

## CLI Parameters

The parser in `demo.py` exposes these main options:

- `--weights`: path to the TorchScript YOLOPv2 weights, default `data/weights/yolopv2.pt`
- `--cnn-model-name`: `inception-v4` or `vgg-16`
- `--source`: image, video, directory, or glob, default `test/example.jpg`
- `--img-size`: inference size, default `640`
- `--conf-thres`: detection confidence threshold, default `0.3`
- `--iou-thres`: NMS IoU threshold, default `0.45`
- `--device`: `cpu` by default, or a CUDA device string

Note: the bundled `test` directory does not contain `example.jpg`; the available sample image is `test/example6.png`, so the parser default looks stale.

## Practical Run Commands

From inside `previous/Source Code - Demo`:

```bash
python demo.py --source test/example6.png
python demo.py --source test/01104.mp4
python demo.py --source test --cnn-model-name inception-v4
```

## Important Findings and Caveats

### 1. Mixed framework runtime

This project depends on both:

- PyTorch for YOLOPv2 inference
- TensorFlow v1 compatibility mode through `tensorflow._api.v2.compat.v1` and `tf_slim` for the camera-geometry CNN

That makes environment setup more fragile than a single-framework project.

### 2. Several CLI options are parsed but not really used

`--project`, `--name`, `--exist-ok`, `--save-txt`, `--save-conf`, and `--nosave` are inherited from a detection-style CLI, but `demo.py` currently writes outputs directly beside the source file and does not implement those options in the actual save path logic.

The default `--source` value also appears outdated relative to the packaged sample files.

### 3. Geometry is computed once per sequence

For videos, the homography is only computed on the first frame and then reused. That is efficient, but it assumes the camera pose remains effectively fixed over the clip.

### 4. Input aspect is normalized early

Frames are resized to `1280x720` before inference. That simplifies the downstream geometry flow, but it also means the processing is not preserving the original image resolution exactly.

### 5. Tracker backend assumptions

SORT depends on `filterpy`, and optionally `lap` for assignment. If `lap` is unavailable, the code falls back to `scipy.optimize.linear_sum_assignment`.

### 6. Matplotlib backend is hard-coded

`utils/utils.py` sets `matplotlib.use('TkAgg')` in the SORT section. That may cause runtime issues on systems where the Tk backend is unavailable.

### 7. The `vgg-16` option may not be runnable as packaged

The `inception-v4` checkpoint bundle looks complete, but the `vgg16` bundle does not currently include the matching `.data` shard for the checkpoint referenced by `demo.py`. In the project's current state, `--cnn-model-name vgg-16` is likely to fail unless those missing checkpoint files are restored.

## High-Level Architecture Summary

The project is best understood as a fused perception demo for road scenes:

- YOLOPv2 detects vehicles and segments road structure.
- A separate CNN estimates camera orientation cues.
- Classical geometry converts image-space information into a top-down view.
- SORT keeps vehicle identities stable across frames.
- OpenCV renders and saves the combined result.

## YOLO26 Upgrade Assessment

Yes, upgrading this project to a newer YOLO-family model such as `YOLO26` is technically possible, but it is not a drop-in replacement for the current `yolopv2.pt` file.

The limiting factor is not object detection alone. The current pipeline depends on three outputs from the PyTorch model path:

- vehicle detections
- drivable-area segmentation
- lane-line segmentation

That means the migration path depends on what `YOLO26` actually provides.

### Case 1: `YOLO26` provides detection plus the same segmentation heads

In this case, the upgrade is feasible with a moderate integration refactor. The main work would be:

- replacing model loading in `demo.py`
- adapting output parsing and post-processing in `demo.py` and `utils/utils.py`
- updating mask extraction if tensor shapes or head layout differ

The camera-geometry CNN, homography generation, bird's-eye-view projection, and SORT tracking could mostly stay as they are.

### Case 2: `YOLO26` is detection-only

In this case, it is not a full replacement for the current architecture. The project would lose the drivable-area and lane-line masks that are used to:

- estimate the road region of interest
- project lane structure into bird's-eye view
- build the current composite visualization

To make a detection-only `YOLO26` usable here, you would need an additional segmentation model or a broader redesign of the pipeline.

### Practical conclusion

The answer is yes in principle, but only if one of these is true:

1. `YOLO26` includes compatible road-segmentation outputs.
2. you are willing to add a separate segmentation component and refactor the integration.

If neither is true, then `YOLO26` is not a meaningful replacement for YOLOPv2 in this specific project.

### Estimated migration risk

- low to medium if `YOLO26` preserves detection plus road-segmentation outputs
- medium to high if `YOLO26` changes tensor formats substantially
- high if `YOLO26` is detection-only and segmentation has to be added separately

## Recommended Next Documentation Targets

If this project will be maintained further, the next useful docs would be:

1. a reproducible environment setup guide for macOS and Windows
2. an explanation of the camera-geometry math and homography construction
3. a cleanup note describing which CLI arguments are legacy and which are actually supported