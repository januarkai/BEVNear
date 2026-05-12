"""SORT (Simple Online and Realtime Tracking) tracker.

Original algorithm: Bewley et al., 2016 — https://github.com/abewley/sort
This module is a self-contained, dependency-minimal re-implementation that
only requires NumPy, SciPy, and FilterPy.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------------------
# Box format converters
# ---------------------------------------------------------------------------

def _bbox_to_z(bbox: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] → Kalman state [cx, cy, area, aspect]."""
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    cx = bbox[0] + w / 2.0
    cy = bbox[1] + h / 2.0
    return np.array([[cx], [cy], [w * h], [w / float(h)]])


def _z_to_bbox(x: np.ndarray, score: float | None = None) -> np.ndarray:
    """Convert Kalman state [cx, cy, area, aspect] → [x1, y1, x2, y2(, score)]."""
    w = np.sqrt(x[2] * x[3])
    h = x[2] / w
    box = np.array([x[0] - w / 2.0, x[1] - h / 2.0, x[0] + w / 2.0, x[1] + h / 2.0])
    if score is None:
        return box.reshape(1, 4)
    return np.concatenate([box, [score]]).reshape(1, 5)


# ---------------------------------------------------------------------------
# IoU helpers
# ---------------------------------------------------------------------------

def _iou_batch(bb_test: np.ndarray, bb_gt: np.ndarray) -> np.ndarray:
    """Vectorised IoU between two (N, 4) and (M, 4) arrays of xyxy boxes."""
    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)
    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    inter = w * h
    area_test = (bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
    area_gt = (bb_gt[..., 2] - bb_gt[..., 0]) * (bb_gt[..., 3] - bb_gt[..., 1])
    return inter / (area_test + area_gt - inter)


def _linear_assignment(cost: np.ndarray) -> np.ndarray:
    """Solve a linear assignment problem; returns (N, 2) index pairs."""
    try:
        import lap  # fast Jonker-Volgenant
        _, x, y = lap.lapjv(cost, extend_cost=True)
        return np.array([[y[i], i] for i in x if i >= 0])
    except ImportError:
        row, col = linear_sum_assignment(cost)
        return np.column_stack([row, col])


# ---------------------------------------------------------------------------
# Kalman-based single-object tracker
# ---------------------------------------------------------------------------

class _KalmanBoxTracker:
    """Kalman filter tracker for one bounding box (constant-velocity model)."""

    _count: int = 0

    def __init__(self, bbox: np.ndarray) -> None:
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        # State-transition matrix (constant velocity)
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1],
        ], dtype=float)
        # Measurement matrix
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ], dtype=float)
        self.kf.R[2:, 2:] *= 10.0
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01
        self.kf.x[:4] = _bbox_to_z(bbox)

        self.time_since_update: int = 0
        self.id: int = _KalmanBoxTracker._count
        _KalmanBoxTracker._count += 1
        self.history: list = []
        self.hits: int = 0
        self.hit_streak: int = 0
        self.age: int = 0

    def update(self, bbox: np.ndarray) -> None:
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(_bbox_to_z(bbox))

    def predict(self) -> np.ndarray:
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] = 0.0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(_z_to_bbox(self.kf.x))
        return self.history[-1]

    def get_state(self) -> np.ndarray:
        return _z_to_bbox(self.kf.x)


# ---------------------------------------------------------------------------
# Multi-object SORT tracker
# ---------------------------------------------------------------------------

class Sort:
    """Online multi-object tracker using Kalman filters and IoU matching.

    Parameters
    ----------
    max_age:
        Maximum number of frames a track can be unmatched before deletion.
    min_hits:
        Minimum consecutive detections before a track is confirmed.
    iou_threshold:
        Minimum IoU for a detection–track match to be accepted.
    """

    def __init__(
        self,
        max_age: int = 1,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
    ) -> None:
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers: List[_KalmanBoxTracker] = []
        self.frame_count: int = 0

    def update(self, dets: np.ndarray) -> np.ndarray:
        """Update tracker with new detections.

        Parameters
        ----------
        dets:
            ``(N, 5)`` array of ``[x1, y1, x2, y2, score]`` detections.
            Pass an empty ``(0, 5)`` array when there are no detections.

        Returns
        -------
        np.ndarray
            ``(M, 5)`` array of active tracks: ``[x1, y1, x2, y2, track_id]``.
        """
        self.frame_count += 1

        # ── 1. Predict new locations for all existing tracks ──────────
        trks = np.zeros((len(self.trackers), 5))
        to_del: List[int] = []
        for t, trk_obj in enumerate(self.trackers):
            pos = trk_obj.predict()[0]
            trks[t] = [*pos, 0]
            if np.any(np.isnan(pos)):
                to_del.append(t)
        for idx in reversed(to_del):
            self.trackers.pop(idx)
        trks = trks[~np.isnan(trks).any(axis=1)]

        # ── 2. Match detections to tracks ─────────────────────────────
        matched, unmatched_dets, unmatched_trks = self._associate(dets, trks)

        # ── 3. Update matched tracks ──────────────────────────────────
        for m in matched:
            self.trackers[m[1]].update(dets[m[0], :])

        # ── 4. Create new tracks for unmatched detections ─────────────
        for i in unmatched_dets:
            self.trackers.append(_KalmanBoxTracker(dets[i, :]))

        # ── 5. Remove dead tracks; collect results ────────────────────
        results: List[np.ndarray] = []
        for trk in reversed(self.trackers):
            d = trk.get_state()[0]
            if (trk.time_since_update < 1) and (
                trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits
            ):
                results.append(np.concatenate([d, [trk.id + 1]]))
            if trk.time_since_update > self.max_age:
                self.trackers.remove(trk)

        return np.stack(results, axis=0) if results else np.empty((0, 5))

    # ------------------------------------------------------------------

    def _associate(
        self,
        dets: np.ndarray,
        trks: np.ndarray,
    ) -> Tuple[np.ndarray, List[int], List[int]]:
        if len(trks) == 0:
            return np.empty((0, 2), dtype=int), list(range(len(dets))), []

        iou_mat = _iou_batch(dets, trks)
        if min(iou_mat.shape) > 0:
            matched_mask = (iou_mat > self.iou_threshold).astype(int)
            if matched_mask.sum(1).max() == 1 and matched_mask.sum(0).max() == 1:
                matched = np.stack(np.where(matched_mask), axis=1)
            else:
                matched = _linear_assignment(-iou_mat)
        else:
            matched = np.empty((0, 2), dtype=int)

        # Filter low-IoU matches
        valid = [m for m in matched if iou_mat[m[0], m[1]] >= self.iou_threshold]
        matched = np.array(valid, dtype=int) if valid else np.empty((0, 2), dtype=int)

        unmatched_dets = [d for d in range(len(dets)) if d not in matched[:, 0]] if len(matched) else list(range(len(dets)))
        unmatched_trks = [t for t in range(len(trks)) if t not in matched[:, 1]] if len(matched) else list(range(len(trks)))

        return matched, unmatched_dets, unmatched_trks
