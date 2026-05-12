"""Generate binary PNG masks for drivable-area and lane-line tasks from BDD100K poly2d annotations.

BDD100K images are 1280×720.  For each annotated frame:
  - All "drivable area" poly2d polygons are painted as a filled white binary mask.
  - All "lane" poly2d polylines are painted as thick white lines (6 px by default).

Outputs go to:
    dataset/generated_masks/bdd100k/drivable/{train,val}/<stem>.png
    dataset/generated_masks/bdd100k/lane/{train,val}/<stem>.png

Usage:
    python src/generate_bdd100k_masks.py [--annotation-dir PATH] [--output-dir PATH]
                                         [--lane-width N] [--splits train val]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# BDD100K native image dimensions
_BDD100K_W = 1280
_BDD100K_H = 720


def _render_drivable_mask(labels: list[dict], width: int, height: int) -> "Image.Image | None":
    from PIL import Image, ImageDraw

    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    drew_anything = False
    for label in labels:
        if label.get("category") != "drivable area":
            continue
        for poly in label.get("poly2d", []):
            verts = poly.get("vertices", [])
            if len(verts) < 3:
                continue
            pts = [tuple(v) for v in verts]
            draw.polygon(pts, fill=255)
            drew_anything = True
    return mask if drew_anything else None


def _render_lane_mask(labels: list[dict], width: int, height: int, lane_width: int) -> "Image.Image | None":
    from PIL import Image, ImageDraw

    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    drew_anything = False
    for label in labels:
        if label.get("category") != "lane":
            continue
        for poly in label.get("poly2d", []):
            verts = poly.get("vertices", [])
            if len(verts) < 2:
                continue
            pts = [tuple(v) for v in verts]
            # Draw polyline as thick line segments; approximates curves with straight lines.
            draw.line(pts, fill=255, width=lane_width)
            drew_anything = True
    return mask if drew_anything else None


def generate_masks(
    annotation_json: Path,
    drivable_out_dir: Path,
    lane_out_dir: Path,
    *,
    lane_width: int = 6,
) -> dict[str, int]:
    """Render masks for a single annotation JSON and return coverage counts."""
    from PIL import Image

    drivable_out_dir.mkdir(parents=True, exist_ok=True)
    lane_out_dir.mkdir(parents=True, exist_ok=True)

    with annotation_json.open("r", encoding="utf-8") as fh:
        frames = json.load(fh)

    stats = {"frames": 0, "drivable_written": 0, "lane_written": 0}
    for frame in frames:
        stats["frames"] += 1
        name = frame.get("name", "")
        stem = Path(name).stem
        labels = frame.get("labels") or []

        drv_mask = _render_drivable_mask(labels, _BDD100K_W, _BDD100K_H)
        if drv_mask is not None:
            drv_mask.save(drivable_out_dir / f"{stem}.png")
            stats["drivable_written"] += 1

        lane_mask = _render_lane_mask(labels, _BDD100K_W, _BDD100K_H, lane_width)
        if lane_mask is not None:
            lane_mask.save(lane_out_dir / f"{stem}.png")
            stats["lane_written"] += 1

    return stats


def parse_args() -> argparse.Namespace:
    default_ann_dir = (
        PROJECT_ROOT
        / "dataset/public/bdd100k_kaggle/bdd100k_labels_release/bdd100k/labels"
    )
    default_out_dir = PROJECT_ROOT / "dataset/generated_masks/bdd100k"
    parser = argparse.ArgumentParser(
        description="Render BDD100K poly2d annotations into binary PNG masks."
    )
    parser.add_argument(
        "--annotation-dir",
        type=Path,
        default=default_ann_dir,
        help="Directory containing bdd100k_labels_images_{train,val}.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_out_dir,
        help="Root output directory.  Subdirs drivable/{train,val} and lane/{train,val} are created.",
    )
    parser.add_argument(
        "--lane-width",
        type=int,
        default=6,
        help="Stroke width (pixels) for lane line polylines.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"],
        choices=["train", "val"],
        help="Splits to process.",
    )
    return parser.parse_args()


def main() -> None:
    try:
        from PIL import Image  # noqa: F401
    except ImportError:
        print("ERROR: Pillow is required.  Run: pip install Pillow", file=sys.stderr)
        sys.exit(1)

    args = parse_args()
    total_stats: dict[str, int] = {}

    for split in args.splits:
        ann_path = args.annotation_dir / f"bdd100k_labels_images_{split}.json"
        if not ann_path.exists():
            print(f"[WARN] Annotation file not found, skipping {split}: {ann_path}")
            continue

        drivable_dir = args.output_dir / "drivable" / split
        lane_dir = args.output_dir / "lane" / split

        print(f"[{split}] Rendering masks from {ann_path} ...")
        stats = generate_masks(ann_path, drivable_dir, lane_dir, lane_width=args.lane_width)
        total_stats[split] = stats

        frames = stats["frames"]
        drv_pct = stats["drivable_written"] / max(frames, 1) * 100
        lane_pct = stats["lane_written"] / max(frames, 1) * 100
        print(
            f"  [{split}] {frames} frames → "
            f"drivable={stats['drivable_written']} ({drv_pct:.1f}%)  "
            f"lane={stats['lane_written']} ({lane_pct:.1f}%)"
        )
        print(f"  drivable masks → {drivable_dir}")
        print(f"  lane masks     → {lane_dir}")

    print("\nDone.")
    print(json.dumps(total_stats, indent=2))


if __name__ == "__main__":
    main()
