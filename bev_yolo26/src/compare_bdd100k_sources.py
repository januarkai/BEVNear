"""Compare the HuggingFace bdd100k dataset with the Kaggle bdd100k dataset.

Produces a side-by-side comparison covering:
  - Sample / split counts
  - Label type coverage (detections, drivable mask, lane mask)
  - Detection category distribution
  - Image ID overlap between the two sources
  - File-size / storage estimate
  - Recommendation for multi-task training

Usage:
    .venv/bin/python src/compare_bdd100k_sources.py [--output PATH]

Prerequisites:
  - Kaggle manifests  : dataset/manifests/kaggle_bdd100k_{train,val,test}.jsonl
  - HF manifest       : dataset/manifests/hf_bdd100k_train.jsonl
    (run src/download_hf_bdd100k.py first if the HF manifest is missing)
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = PROJECT_ROOT / "dataset" / "manifests"

# BDD100K standard 10-class detection labels
BDD100K_CLASS_NAMES = {
    0: "pedestrian",
    1: "rider",
    2: "car",
    3: "truck",
    4: "bus",
    5: "train",
    6: "motorcycle",
    7: "bicycle",
    8: "traffic light",
    9: "traffic sign",
}

HF_MANIFESTS: dict[str, Path] = {
    "train": MANIFEST_DIR / "hf_bdd100k_train.jsonl",
}
KAGGLE_MANIFESTS: dict[str, Path] = {
    "train": MANIFEST_DIR / "kaggle_bdd100k_train.jsonl",
    "val": MANIFEST_DIR / "kaggle_bdd100k_val.jsonl",
    "test": MANIFEST_DIR / "kaggle_bdd100k_test.jsonl",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read_manifest(path: Path, max_rows: int | None = None) -> list[dict]:
    if not path.exists():
        return []
    records = []
    with path.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if max_rows is not None and i >= max_rows:
                break
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _analyse_manifest(records: list[dict]) -> dict:
    total = len(records)
    has_detections = 0
    has_drivable = 0
    has_lane = 0
    has_weather = 0
    has_timeofday = 0
    has_scene = 0
    det_categories: Counter = Counter()
    weather_dist: Counter = Counter()
    timeofday_dist: Counter = Counter()
    scene_dist: Counter = Counter()
    image_ids: set[str] = set()
    total_boxes = 0

    for rec in records:
        img_path = rec.get("image", "")
        img_id = Path(img_path).stem
        image_ids.add(img_id)

        dets = rec.get("detections") or []
        if dets:
            has_detections += 1
            total_boxes += len(dets)
            for det in dets:
                if isinstance(det, dict):
                    lbl = (
                        det.get("label")
                        or det.get("category")
                        or BDD100K_CLASS_NAMES.get(det.get("class_id"), "unknown")
                    )
                    det_categories[lbl] += 1

        if rec.get("drivable_mask"):
            has_drivable += 1
        if rec.get("lane_mask"):
            has_lane += 1

        meta = rec.get("meta") or {}
        if meta.get("weather"):
            has_weather += 1
            weather_dist[meta["weather"]] += 1
        if meta.get("timeofday"):
            has_timeofday += 1
            timeofday_dist[meta["timeofday"]] += 1
        if meta.get("scene"):
            has_scene += 1
            scene_dist[meta["scene"]] += 1

    def pct(n: int) -> str:
        return f"{n / total * 100:.1f}%" if total else "N/A"

    return {
        "total_samples": total,
        "image_ids": image_ids,
        "coverage": {
            "detections": {"count": has_detections, "pct": pct(has_detections)},
            "drivable_mask": {"count": has_drivable, "pct": pct(has_drivable)},
            "lane_mask": {"count": has_lane, "pct": pct(has_lane)},
            "weather_label": {"count": has_weather, "pct": pct(has_weather)},
            "timeofday_label": {"count": has_timeofday, "pct": pct(has_timeofday)},
            "scene_label": {"count": has_scene, "pct": pct(has_scene)},
        },
        "detection_stats": {
            "total_boxes": total_boxes,
            "avg_boxes_per_image": round(total_boxes / has_detections, 2) if has_detections else 0,
            "top_categories": dict(det_categories.most_common(15)),
        },
        "attribute_distributions": {
            "weather": dict(weather_dist.most_common()),
            "timeofday": dict(timeofday_dist.most_common()),
            "scene": dict(scene_dist.most_common()),
        },
    }


def _dir_size_mb(path: Path) -> float | None:
    if not path.exists():
        return None
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / 1024 / 1024, 1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def compare(output_path: Path | None) -> dict:
    print("=" * 70)
    print("BDD100K Dataset Source Comparison")
    print("=" * 70)

    # ---- load manifests ----
    hf_stats: dict[str, dict] = {}
    for split, mpath in HF_MANIFESTS.items():
        if not mpath.exists():
            print(f"[compare] HF manifest not found: {mpath}")
            print("  Run: .venv/bin/python src/download_hf_bdd100k.py")
            hf_stats[split] = {"total_samples": 0}
        else:
            recs = _read_manifest(mpath)
            hf_stats[split] = _analyse_manifest(recs)
            print(f"[compare] Loaded HF {split}: {len(recs):,} records")

    kaggle_stats: dict[str, dict] = {}
    for split, mpath in KAGGLE_MANIFESTS.items():
        if not mpath.exists():
            print(f"[compare] Kaggle manifest not found: {mpath} — skipping")
            kaggle_stats[split] = {"total_samples": 0}
        else:
            recs = _read_manifest(mpath)
            kaggle_stats[split] = _analyse_manifest(recs)
            print(f"[compare] Loaded Kaggle {split}: {len(recs):,} records")

    # ---- totals ----
    hf_total = sum(s["total_samples"] for s in hf_stats.values())
    kaggle_total = sum(s["total_samples"] for s in kaggle_stats.values())

    # ---- image ID overlap ----
    hf_ids: set[str] = set()
    for s in hf_stats.values():
        hf_ids |= s.get("image_ids", set())
    kaggle_ids: set[str] = set()
    for s in kaggle_stats.values():
        kaggle_ids |= s.get("image_ids", set())

    overlap = hf_ids & kaggle_ids
    only_hf = hf_ids - kaggle_ids
    only_kaggle = kaggle_ids - hf_ids

    # ---- disk sizes ----
    hf_dir = PROJECT_ROOT / "dataset" / "public" / "bdd100k_hf"
    kaggle_dir = PROJECT_ROOT / "dataset" / "public" / "bdd100k_kaggle"
    hf_size_mb = _dir_size_mb(hf_dir)
    kaggle_size_mb = _dir_size_mb(kaggle_dir)

    # ---- aggregated coverage summary ----
    def _agg_coverage(stats_dict: dict[str, dict], key: str) -> dict:
        total_samples = sum(s["total_samples"] for s in stats_dict.values())
        total_with = sum(s.get("coverage", {}).get(key, {}).get("count", 0)
                         for s in stats_dict.values())
        pct = f"{total_with / total_samples * 100:.1f}%" if total_samples else "N/A"
        return {"count": total_with, "total": total_samples, "pct": pct}

    coverage_keys = ["detections", "drivable_mask", "lane_mask",
                     "weather_label", "timeofday_label", "scene_label"]

    summary = {
        "sources": {
            "huggingface": {
                "dataset_id": "dgural/bdd100k",
                "url": "https://huggingface.co/datasets/dgural/bdd100k",
                "total_samples": hf_total,
                "splits": {k: v["total_samples"] for k, v in hf_stats.items()},
                "disk_size_mb": hf_size_mb,
                "coverage": {k: _agg_coverage(hf_stats, k) for k in coverage_keys},
                "detection_stats": hf_stats.get("train", {}).get("detection_stats"),
                "attribute_distributions": hf_stats.get("train", {}).get("attribute_distributions"),
            },
            "kaggle": {
                "dataset_id": "solesensei/solesensei_bdd100k",
                "url": "https://www.kaggle.com/datasets/solesensei/solesensei_bdd100k",
                "total_samples": kaggle_total,
                "splits": {k: v["total_samples"] for k, v in kaggle_stats.items()},
                "disk_size_mb": kaggle_size_mb,
                "coverage": {k: _agg_coverage(kaggle_stats, k) for k in coverage_keys},
                "detection_stats": kaggle_stats.get("train", {}).get("detection_stats"),
                "attribute_distributions": kaggle_stats.get("train", {}).get("attribute_distributions"),
            },
        },
        "image_id_overlap": {
            "hf_unique_ids": len(hf_ids),
            "kaggle_unique_ids": len(kaggle_ids),
            "overlap_count": len(overlap),
            "overlap_pct_of_hf": f"{len(overlap)/len(hf_ids)*100:.1f}%" if hf_ids else "N/A",
            "overlap_pct_of_kaggle": f"{len(overlap)/len(kaggle_ids)*100:.1f}%" if kaggle_ids else "N/A",
            "only_in_hf": len(only_hf),
            "only_in_kaggle": len(only_kaggle),
        },
        "recommendation": _generate_recommendation(hf_stats, kaggle_stats),
    }

    # ---- print human-readable report ----
    _print_report(summary)

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Remove non-serialisable sets before saving
        with output_path.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, default=str)
        print(f"\n[compare] Report saved to {output_path}")

    return summary


def _generate_recommendation(hf_stats: dict, kaggle_stats: dict) -> dict:
    hf_drv = sum(s.get("coverage", {}).get("drivable_mask", {}).get("count", 0)
                 for s in hf_stats.values())
    hf_lane = sum(s.get("coverage", {}).get("lane_mask", {}).get("count", 0)
                  for s in hf_stats.values())
    kg_drv = sum(s.get("coverage", {}).get("drivable_mask", {}).get("count", 0)
                 for s in kaggle_stats.values())
    kg_lane = sum(s.get("coverage", {}).get("lane_mask", {}).get("count", 0)
                  for s in kaggle_stats.values())

    notes = []

    if hf_drv == 0 and hf_lane == 0:
        notes.append(
            "HuggingFace dataset has NO segmentation masks (drivable area or lane lines). "
            "It is detection-only + attribute metadata (weather, timeofday, scene)."
        )
    if kg_drv > 0 or kg_lane > 0:
        notes.append(
            "Kaggle dataset contains segmentation masks — required for drivable-area and "
            "lane-line training tasks in this project."
        )

    notes.append(
        "Use Kaggle as the primary training source for multi-task learning. "
        "The HuggingFace dataset can supplement detection training or provide "
        "richer scene/weather attribute annotations."
    )

    if kg_drv > 0:
        notes.append(
            f"Kaggle drivable mask coverage is ~{kg_drv / max(sum(s['total_samples'] for s in kaggle_stats.values()), 1) * 100:.0f}% "
            "of all images (approx). WeightedRandomSampler is applied during training to compensate."
        )

    return {"verdict": "Use Kaggle for multi-task training", "notes": notes}


def _print_report(summary: dict) -> None:
    sep = "-" * 70
    src = summary["sources"]

    print(f"\n{'SAMPLE COUNTS':=^70}")
    print(f"{'Split':<12} {'HuggingFace':>18} {'Kaggle':>18}")
    print(sep)

    all_splits = sorted(set(
        list(src["huggingface"]["splits"].keys()) +
        list(src["kaggle"]["splits"].keys())
    ))
    for split in all_splits:
        hf_n = src["huggingface"]["splits"].get(split, 0)
        kg_n = src["kaggle"]["splits"].get(split, 0)
        print(f"{split:<12} {hf_n:>18,} {kg_n:>18,}")
    print(sep)
    print(f"{'TOTAL':<12} {src['huggingface']['total_samples']:>18,} {src['kaggle']['total_samples']:>18,}")

    hf_sz = src["huggingface"]["disk_size_mb"]
    kg_sz = src["kaggle"]["disk_size_mb"]
    hf_sz_str = f"{hf_sz:,.0f} MB" if hf_sz else "not downloaded"
    kg_sz_str = f"{kg_sz:,.0f} MB" if kg_sz else "not downloaded"
    print(f"{'disk':<12} {hf_sz_str:>18} {kg_sz_str:>18}")

    print(f"\n{'LABEL COVERAGE':=^70}")
    coverage_keys = ["detections", "drivable_mask", "lane_mask",
                     "weather_label", "timeofday_label", "scene_label"]
    print(f"{'Label type':<22} {'HF count':>12} {'HF %':>8} {'KG count':>12} {'KG %':>8}")
    print(sep)
    for k in coverage_keys:
        hf_c = src["huggingface"]["coverage"].get(k, {})
        kg_c = src["kaggle"]["coverage"].get(k, {})
        print(f"{k:<22} {hf_c.get('count', 0):>12,} {hf_c.get('pct', 'N/A'):>8}"
              f" {kg_c.get('count', 0):>12,} {kg_c.get('pct', 'N/A'):>8}")

    print(f"\n{'IMAGE ID OVERLAP':=^70}")
    ov = summary["image_id_overlap"]
    print(f"  HuggingFace unique IDs : {ov['hf_unique_ids']:,}")
    print(f"  Kaggle unique IDs      : {ov['kaggle_unique_ids']:,}")
    print(f"  Overlap                : {ov['overlap_count']:,}  "
          f"({ov['overlap_pct_of_hf']} of HF, {ov['overlap_pct_of_kaggle']} of Kaggle)")
    print(f"  Only in HuggingFace    : {ov['only_in_hf']:,}")
    print(f"  Only in Kaggle         : {ov['only_in_kaggle']:,}")

    hf_det = src["huggingface"].get("detection_stats") or {}
    kg_det = src["kaggle"].get("detection_stats") or {}

    if hf_det.get("top_categories") or kg_det.get("top_categories"):
        print(f"\n{'DETECTION CATEGORIES (top 10)':=^70}")
        hf_cats = hf_det.get("top_categories", {})
        kg_cats = kg_det.get("top_categories", {})
        all_cats = sorted(set(list(hf_cats.keys()) + list(kg_cats.keys())),
                          key=lambda c: -(hf_cats.get(c, 0) + kg_cats.get(c, 0)))[:10]
        print(f"{'Category':<20} {'HF boxes':>12} {'KG train boxes':>16}")
        print(sep)
        for cat in all_cats:
            print(f"{cat:<20} {hf_cats.get(cat, 0):>12,} {kg_cats.get(cat, 0):>16,}")

    hf_attr = src["huggingface"].get("attribute_distributions") or {}
    if hf_attr.get("weather"):
        print(f"\n{'HUGGINGFACE ATTRIBUTE DISTRIBUTIONS':=^70}")
        for attr in ("weather", "timeofday", "scene"):
            dist = hf_attr.get(attr, {})
            if dist:
                print(f"  {attr}: " + ", ".join(f"{k}={v}" for k, v in list(dist.items())[:6]))

    print(f"\n{'RECOMMENDATION':=^70}")
    rec = summary["recommendation"]
    print(f"  Verdict: {rec['verdict']}")
    for note in rec["notes"]:
        # Word-wrap at 66 chars
        words = note.split()
        line = "  • "
        for w in words:
            if len(line) + len(w) + 1 > 70:
                print(line)
                line = "    " + w + " "
            else:
                line += w + " "
        if line.strip():
            print(line)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare HuggingFace vs Kaggle BDD100K datasets")
    parser.add_argument("--output", type=Path,
                        default=PROJECT_ROOT / "output" / "dataset_comparison.json",
                        help="Path to save the JSON comparison report")
    args = parser.parse_args()
    compare(output_path=args.output)


if __name__ == "__main__":
    main()
