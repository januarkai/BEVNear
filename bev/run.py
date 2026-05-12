"""BEV pipeline entry point.

Usage
-----
    python run.py --source test/example6.png
    python run.py --source test/01104.mp4 --device cpu
    python run.py --source data/videos/ --conf-thres 0.4 --canvas-width 800
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from media.loader import LoadImages
from pipeline.config import PipelineConfig
from pipeline.detector import YOLOPv2Detector
from pipeline.yolo26_detector import Yolo26Detector
from pipeline.geometry import compute_bev_homography
from pipeline.tracker import Sort
from pipeline.visualizer import (
    build_da_vis,
    build_ll_binary,
    build_seg_overlay,
    draw_detections,
    project_lane_lines,
    project_vehicles,
    render_bev,
    stitch,
)
from pipeline.output import TrackState, build_track_states
from speed.calibration import BevMetricCalibration
from speed.estimator import SpeedEstimator
from utils.nms import non_max_suppression, scale_coords
from nearmiss import NearMissAdapter


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Bird's-eye-view road-scene visualisation pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--weights",        default="../previous/Source Code - Demo/data/weights/yolopv2.pt", help="YOLOPv2 TorchScript model")
    p.add_argument("--source",         default="test/example6.png",       help="image / video / directory / glob")
    p.add_argument("--img-size",       type=int,   default=640,            help="inference resolution (px, multiple of 32)")
    p.add_argument("--conf-thres",     type=float, default=0.3,            help="detection confidence threshold")
    p.add_argument("--iou-thres",      type=float, default=0.45,           help="NMS IoU threshold")
    p.add_argument("--device",         default="cpu",                      help="torch device: cpu or GPU index")
    p.add_argument("--classes",        nargs="+",  type=int,               help="keep only these COCO class indices")
    p.add_argument("--agnostic-nms",   action="store_true",                help="class-agnostic NMS")
    p.add_argument("--nosave",         action="store_true",                help="skip saving output files")
    p.add_argument("--model-type",     default="yolopv2",                  help="detector backend: yolopv2 | yolo26")
    p.add_argument("--yolo26-da-class", type=int, default=0,              help="YOLO26 seg class index for drivable area")
    p.add_argument("--yolo26-ll-class", type=int, default=1,              help="YOLO26 seg class index for lane lines")
    p.add_argument("--canvas-width",   type=int,   default=640,            help="BEV canvas width (px)")
    p.add_argument("--canvas-height",  type=int,   default=480,            help="BEV canvas height (px)")
    # Speed estimation
    p.add_argument("--road-width-m",   type=float, default=7.0,            help="assumed road width in metres (calibration prior)")
    p.add_argument("--no-speed",       action="store_true",                help="disable speed estimation overlay")
    # Track output
    p.add_argument("--save-tracks",    action="store_true",                help="write per-frame track states to a .tracks.jsonl file")
    # Near-miss prediction
    p.add_argument("--no-nearmiss",    action="store_true",                help="disable near-miss prediction")
    p.add_argument("--nearmiss-samples", type=int, default=30,            help="Monte Carlo sample count per object per frame")
    return p


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(cfg: PipelineConfig) -> None:
    """Execute the full BEV pipeline for all sources described by *cfg*.

    Each frame's track states (position + velocity) are available via
    :func:`~pipeline.output.build_track_states`.  Pass ``--save-tracks``
    on the CLI (or set ``cfg.save_tracks = True``) to write a
    ``<output>.tracks.jsonl`` file alongside the video output.
    """
    print(f"[run] weights : {cfg.weights}")
    print(f"[run] source  : {cfg.source}")
    print(f"[run] device  : {cfg.device}")

    # ── Model & tracker initialisation ────────────────────────────────
    if cfg.model_type == "yolo26":
        detector = Yolo26Detector(
            cfg.weights,
            device=cfg.device,
            img_size=cfg.img_size,
            conf_thres=cfg.conf_thres,
            iou_thres=cfg.iou_thres,
            da_class=cfg.yolo26_da_class,
            ll_class=cfg.yolo26_ll_class,
        )
        print(f"[run] model   : YOLO26  (da_class={cfg.yolo26_da_class}, ll_class={cfg.yolo26_ll_class})")
    else:
        detector = YOLOPv2Detector(cfg.weights, device=cfg.device, img_size=cfg.img_size)
        print("[run] model   : YOLOPv2")
    tracker = Sort(max_age=1, min_hits=3, iou_threshold=0.3)

    dataset = LoadImages(cfg.source, img_size=cfg.img_size, stride=YOLOPv2Detector.STRIDE)

    homography: np.ndarray | None = None
    scale_factor: float | None = None
    speed_estimator: SpeedEstimator | None = None
    near_miss_adapter: NearMissAdapter | None = None

    vid_writer: cv2.VideoWriter | None = None
    vid_path: str | None = None
    tracks_writer = None   # open file handle for .tracks.jsonl
    tracks_path: str | None = None

    for path, img, im0, vid_cap in dataset:
        orig_h, orig_w = im0.shape[:2]

        # ── 1-4. Detection + segmentation ──────────────────────────────
        det_np: np.ndarray
        if cfg.model_type == "yolo26":
            # Yolo26Detector works on the original frame and returns
            # NMS-processed boxes already in original-frame coordinates.
            det_np, da_mask, ll_mask = detector(im0)
        else:
            # ── 1. Joint detection + segmentation (YOLOPv2) ───────────
            raw_pred, da_mask_small, ll_mask_small = detector(img)

            # ── 2. NMS ────────────────────────────────────────────────
            dets_list = non_max_suppression(
                raw_pred,
                cfg.conf_thres,
                cfg.iou_thres,
                classes=cfg.classes,
                agnostic=cfg.agnostic_nms,
            )
            det = dets_list[0]  # single image in batch

            # ── 3. Rescale masks to original frame size ────────────────
            da_mask = cv2.resize(da_mask_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            ll_mask = cv2.resize(ll_mask_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

            # ── 4. Rescale detection boxes to original frame space ─────
            if len(det):
                det = scale_coords(img.shape[1:], det, im0.shape)
                det_np = det.cpu().numpy()
            else:
                det_np = np.empty((0, 6))

        # ── 5. Compute BEV homography (once per source file) ──────────
        if homography is None or (dataset.mode == "video" and dataset.frame == 1):
            homography, scale_factor = compute_bev_homography(
                da_mask, cfg.canvas_width, cfg.canvas_height
            )            # (Re-)initialise speed estimator when geometry changes
            if not cfg.no_speed and dataset.mode == "video":
                fps = float(vid_cap.get(cv2.CAP_PROP_FPS)) if vid_cap else 30.0
                fps = max(fps, 1.0)
                cal = BevMetricCalibration(
                    cfg.canvas_width, cfg.canvas_height,
                    road_width_m=cfg.road_width_m,
                )
                speed_estimator = SpeedEstimator(cal, fps=fps)
                print(f"[speed] estimator ready  fps={fps:.1f}  "
                      f"scale={cal.m_per_px:.4f} m/px")
            if not getattr(cfg, "no_nearmiss", False) and dataset.mode == "video":
                fps_nm = float(vid_cap.get(cv2.CAP_PROP_FPS)) if vid_cap else 30.0
                fps_nm = max(fps_nm, 1.0)
                near_miss_adapter = NearMissAdapter(
                    fps=fps_nm,
                    num_samples=getattr(cfg, "nearmiss_samples", 30),
                )
                near_miss_adapter.reset()
                print(f"[nearmiss] adapter ready  fps={fps_nm:.1f}  "
                      f"samples={near_miss_adapter._predictor.num_samples}")
        # ── 6. Build intermediate representations ─────────────────────
        frame_vis = build_seg_overlay(im0, da_mask, ll_mask)
        draw_detections(frame_vis, det_np)

        if homography is None:
            # Road mask too sparse — save the annotated frame only
            result = frame_vis
        else:
            da_vis = build_da_vis(da_mask)
            ll_binary = build_ll_binary(ll_mask)

            bev_vehicles = project_vehicles(det_np, homography, tracker)
            bev_lanes = project_lane_lines(ll_binary, homography)

            # ── Speed estimation (video only) ───────────────────────────
            speeds: dict = {}
            if speed_estimator is not None and len(bev_vehicles):
                speeds = speed_estimator.update(bev_vehicles)

            # ── Near-miss prediction (video only) ─────────────────────
            nm_results: dict = {}
            if near_miss_adapter is not None and len(bev_vehicles):
                # Estimate ego forward speed from the fleet median (fallback: 0)
                ego_fwd = 0.0
                if speed_estimator is not None and len(bev_vehicles):
                    spds = [speed_estimator.get_speed_kmh(int(r[2])) for r in bev_vehicles]
                    spds = [s / 3.6 for s in spds if s is not None]
                    ego_fwd = float(np.median(spds)) if spds else 0.0
                # build_track_states hasn't run yet; use a lightweight list for the adapter
                _tmp_states = build_track_states(bev_vehicles, cal_ref := (
                    speed_estimator._cal if speed_estimator is not None
                    else BevMetricCalibration(cfg.canvas_width, cfg.canvas_height,
                                              road_width_m=cfg.road_width_m)
                ), speed_estimator, frame=dataset.frame)
                nm_results = near_miss_adapter.update(_tmp_states, ego_speed_mps=ego_fwd)
            # ── Build structured track output ──────────────────────────
            cal_ref = speed_estimator._cal if speed_estimator is not None else BevMetricCalibration(
                cfg.canvas_width, cfg.canvas_height, road_width_m=cfg.road_width_m
            )
            track_states: list[TrackState] = build_track_states(
                bev_vehicles, cal_ref, speed_estimator,
                frame=dataset.frame,
                near_miss_results=nm_results or None,
            )

            # ── Optionally persist to JSONL ───────────────────────────────
            if getattr(cfg, "save_tracks", False) and dataset.mode == "video":
                import json
                out_dir = os.path.dirname(path)
                filename = os.path.basename(path)
                tp = os.path.join(out_dir, f"result_{os.path.splitext(filename)[0]}.tracks.jsonl")
                if tp != tracks_path:
                    if tracks_writer is not None:
                        tracks_writer.close()
                    tracks_path = tp
                    tracks_writer = open(tracks_path, "w", encoding="utf-8")  # noqa: WPS515
                tracks_writer.write(
                    json.dumps({"frame": dataset.frame, "tracks": [s.to_dict() for s in track_states]}) + "\n"
                )

            bev_canvas = render_bev(
                da_vis,
                homography,
                (cfg.canvas_width, cfg.canvas_height),
                bev_vehicles,
                bev_lanes,
                scale_factor or 1.0,
                speeds=speeds or None,
                track_states={s.track_id: s for s in track_states} or None,
            )
            result = stitch(frame_vis, bev_canvas)

        # ── 7. Save output ─────────────────────────────────────────────
        if not cfg.nosave:
            filename = os.path.basename(path)
            out_dir = os.path.dirname(path)
            out_path = os.path.join(out_dir, f"result_{filename}")

            if dataset.mode == "image":
                cv2.imwrite(out_path, result)
                print(f"[run] saved → {out_path}")
            else:
                if vid_path != out_path:
                    vid_path = out_path
                    if vid_writer is not None:
                        vid_writer.release()
                    fps = vid_cap.get(cv2.CAP_PROP_FPS) if vid_cap else 30.0
                    h_out, w_out = result.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    vid_writer = cv2.VideoWriter(out_path, fourcc, fps, (w_out, h_out))
                vid_writer.write(result)

    if vid_writer is not None:
        vid_writer.release()
        print(f"[run] saved → {vid_path}")
    if tracks_writer is not None:
        tracks_writer.close()
        print(f"[run] tracks → {tracks_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = _make_parser().parse_args()

    cfg = PipelineConfig(
        weights=args.weights,
        source=args.source,
        img_size=args.img_size,
        conf_thres=args.conf_thres,
        iou_thres=args.iou_thres,
        device=args.device,
        classes=args.classes,
        agnostic_nms=args.agnostic_nms,
        nosave=args.nosave,
        canvas_width=args.canvas_width,
        canvas_height=args.canvas_height,
        road_width_m=args.road_width_m,
        no_speed=args.no_speed,
        save_tracks=args.save_tracks,
        no_nearmiss=args.no_nearmiss,
        nearmiss_samples=args.nearmiss_samples,
        model_type=args.model_type,
        yolo26_da_class=args.yolo26_da_class,
        yolo26_ll_class=args.yolo26_ll_class,
    )

    with torch.no_grad():
        run(cfg)
