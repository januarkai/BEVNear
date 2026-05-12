from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
from typing import Any


_BDD100K_ARCHIVES = {
    "5a0359c86a0b8713adab1eee9a3041cb": {
        "component": "images",
        "description": "100K images",
    },
    "b86a3e1b7edbcad421b7dad2b3987c94": {
        "component": "detection_annotations",
        "description": "Detection 2020 annotations",
    },
    "0abc320461200b1d7916f82fdcd64a96": {
        "component": "drivable_masks",
        "description": "Drivable-area masks",
    },
    "dfe74f9ed6800765a0047414d620a186": {
        "component": "lane_masks",
        "description": "Lane-marking masks",
    },
}

_SUPPORTED_ARCHIVE_SUFFIXES = (
    ".zip",
    ".tar",
    ".tar.gz",
    ".tgz",
    ".tar.bz2",
    ".tbz",
    ".tbz2",
    ".tar.xz",
    ".txz",
)


def _resolve_path(project_root: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def _resolve_candidate_paths(project_root: Path, value: Any) -> list[Path]:
    if value in (None, ""):
        return []
    raw_values = value if isinstance(value, list) else [value]
    paths = []
    for raw_value in raw_values:
        resolved = _resolve_path(project_root, raw_value)
        if resolved is not None:
            paths.append(resolved)
    return paths


def _first_existing_path(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return paths[0] if paths else None


def _project_relative(project_root: Path, path: Path) -> str:
    path = path.resolve()
    try:
        return str(path.relative_to(project_root))
    except ValueError:
        return str(path)


def _candidate_mask_names(image_name: str, suffixes: list[str]) -> list[str]:
    image_path = Path(image_name)
    stem = image_path.stem
    names = [f"{stem}.png"]
    for suffix in suffixes:
        names.append(f"{stem}{suffix}")
    return names


def _find_first_existing(mask_root: Path | None, candidate_names: list[str]) -> Path | None:
    if mask_root is None or not mask_root.exists():
        return None
    for candidate_name in candidate_names:
        candidate_path = mask_root / candidate_name
        if candidate_path.exists():
            return candidate_path
    stem = Path(candidate_names[0]).stem if candidate_names else None
    if stem:
        matches = sorted(mask_root.rglob(f"{stem}*.png"))
        if matches:
            return matches[0]
    return None


def _resolve_bdd100k_image_path(image_root: Path | None, image_name: str) -> Path | None:
    if image_root is None:
        return None
    image_rel = Path(image_name.lstrip("/"))
    candidates = [
        image_root / image_rel,
        image_root / image_rel.name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[-1]


def _build_image_index(image_root: Path | None) -> dict[str, Path]:
    """Build a filename-stem→path index covering all subdirectories.

    This is called once per split so that per-frame lookups are O(1)
    even when images are scattered across subdirectories (e.g. trainA/trainB).
    """
    if image_root is None or not image_root.exists():
        return {}
    index: dict[str, Path] = {}
    for path in image_root.rglob("*.jpg"):
        # Store by full filename (e.g. "002b485a-3f6603f2.jpg") *and* by stem.
        index[path.name] = path
        index[path.stem] = path
    return index


def _lookup_image(index: dict[str, Path], image_name: str) -> Path | None:
    name = Path(image_name.lstrip("/")).name
    stem = Path(name).stem
    return index.get(name) or index.get(stem)


def _is_supported_archive(path: Path) -> bool:
    return path.is_file() and path.name.lower().endswith(_SUPPORTED_ARCHIVE_SUFFIXES)


def _compute_md5(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bdd100k_component_paths(
    source_root: Path,
    source_config: dict[str, Any],
    project_root: Path | None = None,
) -> dict[str, dict[str, list[Path]]]:
    sections = {
        "images": source_config.get("images", {}),
        "detection_annotations": source_config.get("detection_annotations", {}),
        "drivable_masks": source_config.get("drivable_masks", {}),
        "lane_masks": source_config.get("lane_masks", {}),
    }
    component_paths: dict[str, dict[str, list[Path]]] = {}
    for component_name, section in sections.items():
        split_paths: dict[str, list[Path]] = {}
        for split in ("train", "val", "test"):
            # For mask dirs, try project_root-relative candidates first so that
            # generated masks outside the source root are correctly reported.
            if project_root is not None and component_name in ("drivable_masks", "lane_masks"):
                resolved = _resolve_candidate_paths(project_root, section.get(split)) + \
                           _resolve_candidate_paths(source_root, section.get(split))
            else:
                resolved = _resolve_candidate_paths(source_root, section.get(split))
            if resolved:
                split_paths[split] = resolved
        component_paths[component_name] = split_paths
    return component_paths


def _bdd100k_component_ready(paths: dict[str, list[Path]]) -> bool:
    return bool(paths) and all(any(candidate.exists() for candidate in candidates) for candidates in paths.values())


def _discover_archives(source_root: Path) -> list[Path]:
    archives: list[Path] = []
    seen: set[Path] = set()
    for search_root in (source_root, source_root / "downloads"):
        if not search_root.exists():
            continue
        for candidate in sorted(search_root.iterdir()):
            resolved = candidate.resolve()
            if resolved in seen or not _is_supported_archive(candidate):
                continue
            seen.add(resolved)
            archives.append(resolved)
    return archives


def _normalize_bdd100k_layout(source_root: Path) -> list[str]:
    nested_root = source_root / "bdd100k"
    if not nested_root.exists() or not nested_root.is_dir():
        return []

    normalized_paths = []
    for child_name in ("images", "labels"):
        source_path = nested_root / child_name
        target_path = source_root / child_name
        if source_path.exists() and not target_path.exists():
            shutil.move(str(source_path), str(target_path))
            normalized_paths.append(child_name)

    if normalized_paths:
        try:
            nested_root.rmdir()
        except OSError:
            pass
    return normalized_paths


def _bootstrap_bdd100k_source(
    *,
    project_root: Path,
    source_root: Path,
    source_config: dict[str, Any],
    extract_archives: bool,
) -> dict[str, Any]:
    downloads_root = source_root / "downloads"
    component_paths = _bdd100k_component_paths(source_root, source_config, project_root=project_root)
    normalized_paths = _normalize_bdd100k_layout(source_root)
    discovered_archives = _discover_archives(source_root)
    archive_reports = []
    extracted_components = []
    recognized_components: set[str] = set()
    unrecognized_archives: list[str] = []

    for archive_path in discovered_archives:
        archive_md5 = _compute_md5(archive_path)
        archive_info = _BDD100K_ARCHIVES.get(archive_md5)
        archive_report: dict[str, Any] = {
            "path": _project_relative(project_root, archive_path),
            "size_bytes": archive_path.stat().st_size,
            "md5": archive_md5,
            "recognized": archive_info is not None,
        }
        if archive_info is None:
            unrecognized_archives.append(_project_relative(project_root, archive_path))
            archive_reports.append(archive_report)
            continue

        component_name = str(archive_info["component"])
        recognized_components.add(component_name)
        archive_report["component"] = component_name
        archive_report["description"] = archive_info["description"]

        component_ready = _bdd100k_component_ready(component_paths[component_name])
        if extract_archives and not component_ready:
            shutil.unpack_archive(str(archive_path), str(source_root))
            normalized_paths.extend(_normalize_bdd100k_layout(source_root))
            component_ready = _bdd100k_component_ready(component_paths[component_name])
            archive_report["extracted"] = True
            archive_report["component_ready_after_extract"] = component_ready
            if component_ready:
                extracted_components.append(component_name)
        else:
            archive_report["extracted"] = False
            if not extract_archives and not component_ready:
                archive_report["message"] = "Run prepare_public_data.py with --extract-archives to unpack recognized BDD100K archives."

        archive_reports.append(archive_report)

    available_components = {
        component_name: _bdd100k_component_ready(paths)
        for component_name, paths in component_paths.items()
    }
    required_paths = {
        component_name: {
            split: [_project_relative(project_root, path) for path in split_paths]
            for split, split_paths in paths.items()
        }
        for component_name, paths in component_paths.items()
    }
    missing_components = [
        component_name
        for component_name, is_available in available_components.items()
        if not is_available
    ]
    missing_archive_components = [
        component_name
        for component_name in missing_components
        if component_name not in recognized_components
    ]

    report: dict[str, Any] = {
        "downloads_root": _project_relative(project_root, downloads_root),
        "downloads_root_exists": downloads_root.exists(),
        "recognized_archives": archive_reports,
        "recognized_components": sorted(recognized_components),
        "unrecognized_archives": sorted(unrecognized_archives),
        "required_paths": required_paths,
        "available_components": available_components,
        "missing_components": missing_components,
        "missing_archive_components": missing_archive_components,
        "expected_md5": {
            info["component"]: checksum for checksum, info in _BDD100K_ARCHIVES.items()
        },
    }
    if normalized_paths:
        report["normalized_paths"] = sorted(set(normalized_paths))
    if extracted_components:
        report["extracted_components"] = sorted(set(extracted_components))
    return report


def inspect_bdd100k_archives(
    *,
    project_root: Path,
    source_config: dict[str, Any],
) -> dict[str, Any]:
    source_root = _resolve_path(project_root, source_config.get("root"))
    report: dict[str, Any] = {
        "enabled": bool(source_config.get("enabled", False)),
        "root": str(source_root) if source_root else None,
        "root_exists": bool(source_root and source_root.exists()),
    }
    if not report["enabled"] or source_root is None or not source_root.exists():
        return report
    report.update(
        _bootstrap_bdd100k_source(
            project_root=project_root,
            source_root=source_root,
            source_config=source_config,
            extract_archives=False,
        )
    )
    return report


def _extract_bdd100k_detections(frame: dict[str, Any], class_to_id: dict[str, int]) -> list[dict[str, Any]]:
    records = []
    aliases = {
        "motor": "motorcycle",
        "bike": "bicycle",
    }
    for label in frame.get("labels", []):
        category = str(label.get("category", "")).strip().lower()
        category = aliases.get(category, category)
        if category not in class_to_id:
            continue
        box = label.get("box2d") or {}
        if not {"x1", "y1", "x2", "y2"}.issubset(box):
            continue
        records.append(
            {
                "class_id": class_to_id[category],
                "bbox_xyxy": [float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"])],
            }
        )
    return records


def _load_json_list(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return payload


def _first_existing_dir(candidate_roots: list[Path]) -> Path | None:
    """Return the first candidate Path that exists on disk, or None."""
    for path in candidate_roots:
        if path is not None and path.exists():
            return path
    return None


def _resolve_mask_root(project_root: Path, source_root: Path, value: Any) -> Path | None:
    """Resolve a mask directory path.

    Mask directories may live outside the dataset source root (e.g. generated
    masks under dataset/generated_masks/…).  Try project_root-relative first,
    then source_root-relative, and return the first one that exists on disk.
    If neither exists, return the project_root-relative candidate as a
    non-existent placeholder (so _find_first_existing can do the final check).
    """
    project_candidates = _resolve_candidate_paths(project_root, value)
    source_candidates = _resolve_candidate_paths(source_root, value)
    existing = _first_existing_dir(project_candidates + source_candidates)
    if existing is not None:
        return existing
    # Fall back to first project-root candidate (may not exist; caller must check)
    return project_candidates[0] if project_candidates else (source_candidates[0] if source_candidates else None)


def _build_bdd100k_records(
    *,
    project_root: Path,
    source_config: dict[str, Any],
    class_to_id: dict[str, int],
    extract_archives: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    source_root = _resolve_path(project_root, source_config.get("root"))
    report: dict[str, Any] = {
        "enabled": bool(source_config.get("enabled", False)),
        "root": str(source_root) if source_root else None,
        "root_exists": bool(source_root and source_root.exists()),
        "records": {"train": 0, "val": 0, "test": 0},
    }
    records_by_split = {"train": [], "val": [], "test": []}
    if not report["enabled"] or source_root is None or not source_root.exists():
        return records_by_split, report

    report["bootstrap"] = _bootstrap_bdd100k_source(
        project_root=project_root,
        source_root=source_root,
        source_config=source_config,
        extract_archives=extract_archives,
    )

    images_config = source_config.get("images", {})
    detection_config = source_config.get("detection_annotations", {})
    drivable_config = source_config.get("drivable_masks", {})
    lane_config = source_config.get("lane_masks", {})

    for split in ("train", "val", "test"):
        image_root = _first_existing_path(_resolve_candidate_paths(source_root, images_config.get(split)))
        detection_path = _first_existing_path(_resolve_candidate_paths(source_root, detection_config.get(split)))
        # Mask dirs may be outside the source root (e.g. generated_masks/); try
        # project_root first so project-relative paths in the config are found.
        drivable_root = _resolve_mask_root(project_root, source_root, drivable_config.get(split))
        lane_root = _resolve_mask_root(project_root, source_root, lane_config.get(split))

        # Build a full-tree filename index once per split (covers trainA/trainB etc.).
        image_index = _build_image_index(image_root)

        if detection_path and detection_path.exists():
            frames = _load_json_list(detection_path)
            for frame in frames:
                image_name = frame.get("name")
                if not image_name:
                    continue
                image_path = _lookup_image(image_index, str(image_name))
                if image_path is None:
                    continue
                drivable_mask = _find_first_existing(
                    drivable_root,
                    _candidate_mask_names(
                        str(image_name),
                        # Official drivable-area release suffixes, then seg fallbacks
                        # (solesensei Kaggle repack uses _train_id.png from the seg archive).
                        ["_drivable_id.png", "_drivable_color.png", "_train_id.png", "_train_color.png"],
                    ),
                )
                lane_mask = _find_first_existing(
                    lane_root,
                    _candidate_mask_names(
                        str(image_name),
                        ["_lane_id.png", "_lane_color.png", "_lane.png", "_train_id.png"],
                    ),
                )
                record: dict[str, Any] = {
                    "image": _project_relative(project_root, image_path),
                    "detections": _extract_bdd100k_detections(frame, class_to_id),
                    "source": "bdd100k",
                }
                if drivable_mask is not None:
                    record["drivable_mask"] = _project_relative(project_root, drivable_mask)
                if lane_mask is not None:
                    record["lane_mask"] = _project_relative(project_root, lane_mask)
                records_by_split[split].append(record)
        elif image_index:
            for image_path in sorted(image_index[k] for k in image_index if k.endswith(".jpg")):
                records_by_split[split].append(
                    {
                        "image": _project_relative(project_root, image_path),
                        "detections": [],
                        "source": "bdd100k",
                    }
                )

        report["records"][split] = len(records_by_split[split])
    return records_by_split, report


def _build_culane_records(
    *,
    project_root: Path,
    source_config: dict[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    source_root = _resolve_path(project_root, source_config.get("root"))
    report: dict[str, Any] = {
        "enabled": bool(source_config.get("enabled", False)),
        "root": str(source_root) if source_root else None,
        "root_exists": bool(source_root and source_root.exists()),
        "records": {"train": 0, "val": 0, "test": 0},
    }
    records_by_split = {"train": [], "val": [], "test": []}
    if not report["enabled"] or source_root is None or not source_root.exists():
        return records_by_split, report

    split_lists = source_config.get("split_lists", {})
    for split in ("train", "val", "test"):
        list_path = _resolve_path(source_root, split_lists.get(split))
        if list_path is None or not list_path.exists():
            continue
        with list_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split()
                image_rel = parts[0].lstrip("/")
                image_path = source_root / image_rel
                if not image_path.exists():
                    continue
                record: dict[str, Any] = {
                    "image": _project_relative(project_root, image_path),
                    "detections": [],
                    "source": "culane",
                }
                if len(parts) > 1 and parts[1] not in {"0", "-1"}:
                    lane_mask_path = source_root / parts[1].lstrip("/")
                    if lane_mask_path.exists():
                        record["lane_mask"] = _project_relative(project_root, lane_mask_path)
                records_by_split[split].append(record)
        report["records"][split] = len(records_by_split[split])
    return records_by_split, report


def _write_manifest(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def build_public_manifests(
    dataset_config: dict[str, Any],
    *,
    project_root: Path,
    check_only: bool = False,
    strict: bool = False,
    extract_archives: bool = False,
) -> dict[str, Any]:
    public_sources = dataset_config.get("public_sources") or {}
    detection_classes = [str(class_name).lower() for class_name in dataset_config.get("labels", {}).get("detection_classes", [])]
    class_to_id = {class_name: index for index, class_name in enumerate(detection_classes)}
    merged_records = {"train": [], "val": [], "test": []}
    source_reports: dict[str, Any] = {}

    builders = {
        "bdd100k": lambda config: _build_bdd100k_records(
            project_root=project_root,
            source_config=config,
            class_to_id=class_to_id,
            extract_archives=extract_archives,
        ),
        "culane": lambda config: _build_culane_records(
            project_root=project_root,
            source_config=config,
        ),
    }

    strict_failures = []
    for source_name, source_config in public_sources.items():
        builder = builders.get(source_name)
        if builder is None:
            source_reports[source_name] = {
                "enabled": bool(source_config.get("enabled", False)),
                "supported": False,
                "message": "No builder implemented for this source yet.",
            }
            continue
        records_by_split, report = builder(source_config)
        report["supported"] = True
        source_reports[source_name] = report
        if report.get("enabled"):
            if not report.get("root_exists"):
                strict_failures.append(source_name)
            else:
                missing_components = report.get("bootstrap", {}).get("missing_components", [])
                if missing_components:
                    component_list = ", ".join(missing_components)
                    strict_failures.append(f"{source_name} ({component_list})")
        for split in ("train", "val", "test"):
            merged_records[split].extend(records_by_split[split])

    manifest_counts = {}
    if strict and strict_failures:
        source_list = ", ".join(sorted(strict_failures))
        raise FileNotFoundError(f"Missing enabled public dataset inputs: {source_list}")

    for split in ("train", "val", "test"):
        output_path_value = dataset_config.get(f"{split}_manifest")
        output_path = Path(output_path_value) if output_path_value else None
        manifest_counts[split] = len(merged_records[split])
        if not check_only and output_path is not None:
            _write_manifest(output_path, merged_records[split])

    return {
        "dataset": dataset_config.get("name"),
        "description": dataset_config.get("description"),
        "public_sources": source_reports,
        "manifest_counts": manifest_counts,
        "check_only": check_only,
    }
