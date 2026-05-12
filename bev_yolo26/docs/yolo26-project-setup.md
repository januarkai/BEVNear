# YOLO26 Project Setup

This repository now follows the training strategy in `docs/yolo26-training-strategy.md` with a project scaffold that matches the existing directory layout.

The default data path now assumes public datasets, not a private custom corpus.

There is now an additional dataset config for the Kaggle repack `solesensei/solesensei_bdd100k` at `config/datasets/kaggle_bdd100k_multitask.yaml`.

## What is ready

- `config/datasets/` contains unified manifest definitions.
- `config/datasets/public_multitask.yaml` points to the supported public sources.
- `config/experiments/` contains a production track config and a smoke-test config.
- `src/train.py` runs phase-based training or a dry-run validation.
- `src/validate_dataset.py` checks manifest availability and task coverage.
- `src/prepare_public_data.py` builds unified manifests from public dataset roots.
- `model/multitask_yolo26.py` defines the shared multi-task wrapper with drivable-area and lane-line semantic heads, plus an optional geometry head.
- `utils/` contains config loading, manifest inspection, data loading, losses, and the strategy trainer.

## Public dataset plan

- `BDD100K` is the default public source for detection, drivable area, and lane masks.
- `CULane` can be enabled as a public lane-only supplement.
- Geometry remains disabled in the default experiment, which matches the strategy doc's first migration track.

## What still needs a real YOLO26 implementation

The production config uses `model.provider: external_yolo26`.

That adapter is intentionally left as a stub in `model/multitask_yolo26.py`, because the exact feature taps and detection loss wiring depend on the official YOLO26 codebase or fork you decide to use.

Use the smoke config if you want to validate the scaffold before wiring the real backbone.

## Recommended flow

1. Download the four official `BDD100K` packages and place the archives in `dataset/public/bdd100k/downloads/`.
2. Optionally download `CULane` into `dataset/public/culane` and enable it in `config/datasets/public_multitask.yaml`.
3. Verify the BDD100K archive checksums before extraction:

   ```bash
   .venv/bin/python src/check_bdd100k_archives.py --strict
   ```

4. Inspect the configured public roots and unpack any recognized BDD100K archives:

   ```bash
   .venv/bin/python src/prepare_public_data.py --check-only --extract-archives
   ```

5. Build unified JSONL manifests under `dataset/manifests/`:

   ```bash
   .venv/bin/python src/prepare_public_data.py --extract-archives
   ```

6. Validate the manifests:

   ```bash
   .venv/bin/python src/validate_dataset.py
   ```

7. Put your official checkpoint in `weights/`, for example `weights/yolo26s.pt`.
8. Validate the experiment scaffold:

   ```bash
   .venv/bin/python src/train.py --dry-run
   ```

9. Wire the external YOLO26 adapter.
10. Start Track 1 training with `config/experiments/yolo26s_multitask.yaml`.

`src/prepare_public_data.py --strict` now fails if an enabled public dataset root exists but still lacks required inputs. That is useful after archive extraction when you want a hard stop instead of a report.

`src/check_bdd100k_archives.py --strict` fails if the expected BDD100K archive coverage is incomplete or if unknown archives are present in the download area.

If you are using the Kaggle repack instead of the official archives, extract it under `dataset/public/bdd100k_kaggle/` and run:

```bash
.venv/bin/python src/prepare_public_data.py --check-only --dataset config/datasets/kaggle_bdd100k_multitask.yaml
.venv/bin/python src/prepare_public_data.py --dataset config/datasets/kaggle_bdd100k_multitask.yaml
```

The Kaggle config is path-tolerant for the common `bdd100k`, `bdd100k_labels_release`, and `bdd100k_seg` layout variants.

## Public data references

- `BDD100K`: public driving dataset with detection, lane detection, and drivable-area segmentation tasks.
- `CULane`: public lane detection dataset with train and validation segmentation labels.

