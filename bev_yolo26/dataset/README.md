# Dataset Layout

This project is now set up to use public datasets by default. You do not need to create your own dataset just to start training the Track 1 model.

## Public datasets used by default

- `BDD100K` is the primary public source for vehicle detection, drivable-area masks, and lane masks.
- `CULane` is an optional public lane-only supplement if you want extra lane coverage.
- Geometry stays disabled in the default experiment, which matches the strategy doc's recommendation to keep geometry separate during the first migration.

## Expected local layout

- `dataset/public/bdd100k/...`
- `dataset/public/culane/...` if enabled in `config/datasets/public_multitask.yaml`
- `dataset/manifests/public_train.jsonl`
- `dataset/manifests/public_val.jsonl`
- `dataset/manifests/public_test.jsonl`

## Workflow

1. Download the public datasets into `dataset/public/`.
2. Check the configured roots:

   ```bash
   python src/prepare_public_data.py --check-only
   ```

3. Build the unified manifests from the public sources:

   ```bash
   python src/prepare_public_data.py
   ```

4. Validate the generated manifests:

   ```bash
   python src/validate_dataset.py
   ```

## Unified JSONL schema

Each generated JSONL line follows this shape:

```json
{
  "image": "dataset/public/bdd100k/images/100k/train/000001.jpg",
  "detections": [
    {"class_id": 0, "bbox_xyxy": [120.0, 210.0, 260.0, 355.0]},
    {"class_id": 2, "bbox_xyxy": [300.0, 200.0, 430.0, 360.0]}
  ],
  "drivable_mask": "dataset/public/bdd100k/labels/drivable/masks/train/000001.png",
  "lane_mask": "dataset/public/bdd100k/labels/lane/masks/train/000001.png",
  "source": "bdd100k"
}
```

Notes:

- Paths can be absolute or project-root relative.
- Lane-only public datasets are allowed to omit detections and drivable masks.
- Geometry is optional and remains off in the default training config.
- Use the class order from `config/datasets/public_multitask.yaml`.
