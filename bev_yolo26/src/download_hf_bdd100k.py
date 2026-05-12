"""Download dgural/bdd100k from HuggingFace Hub and build a manifest.

Dataset: https://huggingface.co/datasets/dgural/bdd100k
Content : 20,001 images (train split only), detections + weather / timeofday / scene
          No drivable-area or lane-line segmentation masks.
Size    : ~695 MB

Usage:
    .venv/bin/python src/download_hf_bdd100k.py [--dest DEST] [--max-samples N]

Output:
    dataset/public/bdd100k_hf/
        images/          <- JPEG files named <image_id>.jpg
    dataset/manifests/
        hf_bdd100k_train.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HF_DATASET_ID = "dgural/bdd100k"
DEFAULT_DEST = PROJECT_ROOT / "dataset" / "public" / "bdd100k_hf"
MANIFEST_DIR = PROJECT_ROOT / "dataset" / "manifests"


def _python() -> str:
    return sys.executable


def _ensure_deps() -> None:
    missing = []
    try:
        import datasets  # noqa: F401
    except ImportError:
        missing.append("datasets")
    try:
        import PIL  # noqa: F401
    except ImportError:
        missing.append("Pillow")
    if missing:
        import subprocess
        print(f"[hf-download] Installing missing packages: {missing}")
        subprocess.check_call([_python(), "-m", "pip", "install", "--quiet"] + missing)


def _extract_bbox(det: dict) -> list[float] | None:
    """Convert HF detection bbox to [x1, y1, x2, y2] absolute pixel coords.

    HF imagefolder detections typically store bbox as a dict with keys
    xmin/ymin/xmax/ymax (absolute pixels) or x/y/width/height (normalised).
    We normalise to [xmin, ymin, xmax, ymax] in absolute pixels.
    """
    if not det:
        return None
    b = det.get("bbox", det)
    if isinstance(b, (list, tuple)) and len(b) == 4:
        return [float(v) for v in b]
    if "xmin" in b:
        return [float(b["xmin"]), float(b["ymin"]), float(b["xmax"]), float(b["ymax"])]
    if "x" in b:
        return [float(b["x"]), float(b["y"]),
                float(b["x"]) + float(b["width"]), float(b["y"]) + float(b["height"])]
    return None


def _label_of(field_value) -> str | None:
    """Extract string label from a Classification-style field."""
    if field_value is None:
        return None
    if isinstance(field_value, str):
        return field_value
    if isinstance(field_value, dict):
        return field_value.get("label") or field_value.get("name")
    return str(field_value)


def download(dest: Path, max_samples: int | None) -> Path:
    _ensure_deps()
    import datasets as hf_datasets

    print(f"[hf-download] Loading {HF_DATASET_ID} …")
    ds = hf_datasets.load_dataset(HF_DATASET_ID, split="train", trust_remote_code=False)
    print(f"[hf-download] {len(ds):,} samples in train split")

    images_dir = dest / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    manifest_path = MANIFEST_DIR / "hf_bdd100k_train.jsonl"
    total = len(ds) if max_samples is None else min(max_samples, len(ds))

    # Probe first sample to understand the schema
    sample0 = ds[0]
    available_keys = set(sample0.keys())
    print(f"[hf-download] Sample fields: {sorted(available_keys)}")

    written = 0
    skipped = 0

    with manifest_path.open("w", encoding="utf-8") as mf:
        for idx in range(total):
            sample = ds[idx]

            # ---- image ----
            pil_image = sample.get("image")
            if pil_image is None:
                skipped += 1
                continue

            # Derive image ID from available metadata or index
            img_id = (
                sample.get("id")
                or sample.get("image_id")
                or sample.get("filepath")
                or f"hf_{idx:06d}"
            )
            if isinstance(img_id, str):
                img_id = Path(img_id).stem  # strip path/extension

            img_path = images_dir / f"{img_id}.jpg"
            if not img_path.exists():
                pil_image.convert("RGB").save(str(img_path), format="JPEG", quality=95)

            # ---- detections ----
            raw_dets = sample.get("detections") or sample.get("objects") or []
            if isinstance(raw_dets, dict):
                # Some HF datasets wrap list in a dict: {"label": [...], "bbox": [...]}
                labels_list = raw_dets.get("label", raw_dets.get("labels", []))
                bboxes_list = raw_dets.get("bbox", raw_dets.get("bboxes", []))
                raw_dets = [
                    {"label": lbl, "bbox": bb}
                    for lbl, bb in zip(labels_list, bboxes_list)
                ]

            detections: list[dict] = []
            for det in (raw_dets or []):
                if not isinstance(det, dict):
                    continue
                label = _label_of(det.get("label") or det.get("labels"))
                bbox = _extract_bbox(det)
                if label:
                    entry: dict = {"label": label}
                    if bbox:
                        entry["bbox"] = bbox
                    detections.append(entry)

            # ---- metadata labels ----
            weather = _label_of(sample.get("weather"))
            timeofday = _label_of(sample.get("timeofday"))
            scene = _label_of(sample.get("scene"))

            record: dict = {
                "image": str(img_path.relative_to(PROJECT_ROOT)),
                "detections": detections or None,
                "drivable_mask": None,
                "lane_mask": None,
                "meta": {
                    "source": "hf_bdd100k",
                    "image_id": img_id,
                    "weather": weather,
                    "timeofday": timeofday,
                    "scene": scene,
                },
            }
            mf.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

            if written % 1000 == 0:
                pct = written / total * 100
                print(f"  {written:,}/{total:,}  ({pct:.0f}%)", end="\r", flush=True)

    print(f"\n[hf-download] Done — {written:,} records written to {manifest_path}")
    if skipped:
        print(f"[hf-download] Skipped {skipped} samples with no image data")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download dgural/bdd100k from HuggingFace")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST,
                        help="Destination directory for images")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit number of samples (useful for testing)")
    args = parser.parse_args()

    manifest = download(dest=args.dest, max_samples=args.max_samples)
    print(f"[hf-download] Manifest: {manifest}")


if __name__ == "__main__":
    main()
