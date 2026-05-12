# YOLO26 Multi-Task Training

Multi-task training scaffold for YOLO26 (via YOLO11 backbone) producing vehicle detections, drivable-area segmentation, and lane-line segmentation — designed for BEV pipeline parity with the original YOLOPv2-based demo.

---

## Requirements

- Python 3.10+
- CUDA 12.4 driver (NVIDIA driver ≥ 550.x)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

---

## Dataset

Uses the [BDD100K Kaggle repack](https://www.kaggle.com/datasets/solesensei/solesensei_bdd100k) (~9.9 GB).

**Download and extract:**
```bash
.venv/bin/python src/download_kaggle_bdd100k.py
```

Requires `~/.kaggle/kaggle.json` with valid `username` and `key`. See [Kaggle API docs](https://www.kaggle.com/docs/api).

Dataset lands at `dataset/public/bdd100k_kaggle/`.

**Build manifests:**
```bash
.venv/bin/python src/prepare_public_data.py
```

**Validate manifests:**
```bash
.venv/bin/python src/validate_dataset.py
```

Expected output: 69,863 train / 10,000 val / 20,000 test records.

---

## Training

All parameters live in the experiment config. The CLI takes only a config path.

**Dry-run** (validate config, no training):
```bash
.venv/bin/python src/train.py --dry-run
```

**Full training** (default experiment):
```bash
.venv/bin/python src/train.py
```

**Alternate experiment config:**
```bash
.venv/bin/python src/train.py --config config/experiments/yolo26_scaffold_smoke.yaml
```

---

## Experiment Configs

| File | Purpose |
|---|---|
| `config/experiments/yolo26s_multitask.yaml` | Production: YOLO11s backbone, 95 epochs across 5 phases |
| `config/experiments/yolo26_scaffold_smoke.yaml` | Smoke test: mock backbone, 1 epoch on CPU |

Each config declares its own `dataset` and `output_dir`, so switching experiments requires no CLI flags.

**Key fields:**

```yaml
dataset: config/datasets/kaggle_bdd100k_multitask.yaml  # dataset config path
output_dir: output/runs/yolo26s_multitask                # where logs/checkpoints go
model:
  provider: external_yolo26   # or mock
  variant: yolo26s             # maps to yolo11s.pt
  checkpoint: weights/yolo26s.pt
  allow_mock_detection: true   # zero detection loss while seg heads warm up
training:
  batch_size: 8
  num_workers: 4
  phases:                      # sequential training phases
    - name: backbone_warm_start
      epochs: 5
      ...
```

---

## Training Output

Each run writes to `output_dir/history/<run_id>/`:

| File | Contents |
|---|---|
| `train_<run_id>.log` | Timestamped log of all events |
| `history_<run_id>.jsonl` | Per-epoch metrics (one JSON object per line) |
| `history_<run_id>.csv` | Same metrics as CSV for spreadsheet/pandas use |
| `summary_<run_id>.json` | Live-updated run summary with best/latest by phase |

Checkpoints are saved per phase under `checkpoint/<experiment_name>/<phase_name>.pt`.

---

## Project Structure

```
config/
  datasets/          # dataset configs (paths, class labels, mask encoding)
  experiments/       # experiment configs (model, training phases, losses)
dataset/
  manifests/         # built by prepare_public_data.py
  public/            # downloaded datasets
docs/
  yolo26-training-strategy.md
model/
  multitask_yolo26.py   # YOLO26MultiTaskModel, ExternalYOLO26Backbone, heads
src/
  train.py              # training entry point
  prepare_public_data.py
  validate_dataset.py
  download_kaggle_bdd100k.py
utils/
  config.py             # YAML loading and path resolution
  data.py               # MultiTaskDataset, build_dataloader
  losses.py             # drivable_area_loss, lane_line_loss, geometry_loss
  trainer.py            # StrategyTrainer, TrainingHistoryLogger
weights/               # place yolo26s.pt here for production training
```

---

## Status

| Component | Status |
|---|---|
| Training scaffold | Ready |
| BDD100K dataset | Downloaded and manifested |
| YOLO11 backbone adapter | Wired (auto-downloads yolo11s.pt on first run) |
| Detection loss | Zeroed (`allow_mock_detection: true`) — seg heads train normally |
| Drivable-area segmentation | Ready (class-ID mask decoding fixed) |
| Lane-line segmentation | Ready (no dedicated masks in this repack) |
| Geometry head | Disabled — enable via `geometry_head.enabled: true` in experiment config |
| Real YOLO26 detection loss | Pending — wire into `ExternalYOLO26Backbone.compute_detection_loss` |
