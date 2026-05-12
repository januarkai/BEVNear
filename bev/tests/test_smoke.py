"""Smoke tests for the BEV pipeline modules.

Run from the ``bev/`` directory:

    python -m pytest tests/ -v

No GPU or model weights are required — all tests use synthetic data.
"""
from __future__ import annotations

import sys
import os
import warnings

# Allow imports from the bev/ root when running tests directly
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
import torch


# ---------------------------------------------------------------------------
# utils.nms
# ---------------------------------------------------------------------------

class TestNMS:
    def _make_pred(self, n: int = 5) -> torch.Tensor:
        """Create a fake (1, N, 85) prediction tensor with confident boxes."""
        pred = torch.zeros(1, n, 85)
        for i in range(n):
            pred[0, i, 0] = 100.0 + i * 50   # cx
            pred[0, i, 1] = 100.0             # cy
            pred[0, i, 2] = 40.0              # w
            pred[0, i, 3] = 80.0              # h
            pred[0, i, 4] = 0.9               # objectness
            pred[0, i, 5] = 0.9               # class 0 confidence
        return pred

    def test_returns_list(self):
        from utils.nms import non_max_suppression
        pred = self._make_pred()
        out = non_max_suppression(pred, conf_thres=0.3, iou_thres=0.45)
        assert isinstance(out, list)
        assert len(out) == 1

    def test_output_shape(self):
        from utils.nms import non_max_suppression
        pred = self._make_pred(n=3)
        out = non_max_suppression(pred, conf_thres=0.3, iou_thres=0.45)
        assert out[0].shape[1] == 6   # xyxy + conf + cls

    def test_scale_coords_roundtrip(self):
        from utils.nms import scale_coords
        coords = torch.tensor([[10.0, 20.0, 50.0, 80.0]])
        # Same shape → identity
        result = scale_coords((100, 100), coords.clone(), (100, 100, 3))
        assert result.shape == (1, 4)


# ---------------------------------------------------------------------------
# pipeline.geometry
# ---------------------------------------------------------------------------

class TestGeometry:
    def _road_mask(self, h: int = 720, w: int = 1280) -> np.ndarray:
        """Create a trapezoid road mask in the lower portion of the frame."""
        mask = np.zeros((h, w), dtype=np.int32)
        # Trapezoid: wide at bottom, narrow at top-centre
        for y in range(h // 2, h):
            frac = (y - h // 2) / (h // 2)
            x0 = int(w * 0.3 * (1 - frac) + w * 0.1 * frac)
            x1 = int(w * 0.7 * (1 - frac) + w * 0.9 * frac)
            mask[y, x0:x1] = 1
        return mask

    def test_homography_shape(self):
        from pipeline.geometry import compute_bev_homography
        mask = self._road_mask()
        H, sf = compute_bev_homography(mask, canvas_w=640, canvas_h=480)
        assert H is not None
        assert H.shape == (3, 3)
        assert sf is not None and sf > 0

    def test_sparse_mask_returns_none(self):
        from pipeline.geometry import compute_bev_homography
        sparse = np.zeros((720, 1280), dtype=np.int32)
        sparse[360, 640] = 1   # only one pixel
        H, sf = compute_bev_homography(sparse, canvas_w=640, canvas_h=480)
        assert H is None and sf is None

    def test_find_seg_roi(self):
        from pipeline.geometry import find_seg_roi
        mask = self._road_mask()
        min_y, max_y, min_x, max_x = find_seg_roi(mask)
        # Basic sanity: min_y row ≤ max_y row
        assert min_y[0] <= max_y[0]


# ---------------------------------------------------------------------------
# pipeline.tracker (Sort)
# ---------------------------------------------------------------------------

class TestSort:
    def _dets(self, n: int = 3) -> np.ndarray:
        dets = np.zeros((n, 5))
        for i in range(n):
            dets[i] = [100 + i * 60, 200, 150 + i * 60, 280, 0.9]
        return dets

    def test_update_returns_array(self):
        from pipeline.tracker import Sort
        tracker = Sort(max_age=1, min_hits=1)
        result = tracker.update(self._dets())
        assert isinstance(result, np.ndarray)

    def test_empty_dets(self):
        from pipeline.tracker import Sort
        tracker = Sort()
        result = tracker.update(np.empty((0, 5)))
        assert result.shape == (0, 5)

    def test_track_ids_positive(self):
        from pipeline.tracker import Sort
        tracker = Sort(max_age=5, min_hits=1)
        for _ in range(5):
            result = tracker.update(self._dets(n=2))
        if len(result):
            assert (result[:, 4] > 0).all()


# ---------------------------------------------------------------------------
# pipeline.visualizer
# ---------------------------------------------------------------------------

class TestVisualizer:
    def _masks(self, h: int = 240, w: int = 320) -> tuple:
        da = np.zeros((h, w), dtype=np.int32)
        da[h // 2:, w // 4: 3 * w // 4] = 1
        ll = np.zeros((h, w), dtype=np.int32)
        ll[h // 2:, w // 2] = 1
        return da, ll

    def test_build_seg_overlay(self):
        from pipeline.visualizer import build_seg_overlay
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        da, ll = self._masks()
        out = build_seg_overlay(frame, da, ll)
        assert out.shape == frame.shape
        assert out.dtype == np.uint8

    def test_stitch_height_match(self):
        from pipeline.visualizer import stitch
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        bev = np.zeros((240, 320, 3), dtype=np.uint8)
        result = stitch(frame, bev)
        assert result.shape[0] == 480   # heights must match

    def test_render_bev_shape(self):
        from pipeline.geometry import compute_bev_homography
        from pipeline.visualizer import render_bev

        h, w = 720, 1280
        da = np.zeros((h, w), dtype=np.int32)
        da[360:, 400:880] = 1
        da_vis = np.zeros((h, w, 3), dtype=np.uint8)
        da_vis[da == 1] = (0, 125, 255)

        H, sf = compute_bev_homography(da, canvas_w=640, canvas_h=480)
        assert H is not None

        canvas = render_bev(da_vis, H, (640, 480), np.empty((0, 3)), [], sf)
        assert canvas.shape == (480, 640, 3)

    def test_fit_lanes_vertical_component_no_rankwarning(self):
        from pipeline.visualizer import _fit_lanes

        labels = np.zeros((120, 160), dtype=np.int32)
        # A tall, nearly vertical lane component (ill-conditioned for y=f(x)).
        labels[20:110, 78:81] = 1

        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            lanes = _fit_lanes(2, labels)

        assert len(lanes) >= 1
        rank_warnings = [w for w in rec if "Polyfit may be poorly conditioned" in str(w.message)]
        assert len(rank_warnings) == 0


# ---------------------------------------------------------------------------
# io.loader (without real media files)
# ---------------------------------------------------------------------------

class TestLoadImages:
    def test_missing_source_raises(self):
        from media.loader import LoadImages
        with pytest.raises(FileNotFoundError):
            LoadImages("/nonexistent/path/that/does/not/exist.jpg")

    def test_letterbox_output_multiple_of_stride(self):
        from media.loader import LoadImages
        import importlib
        loader_mod = importlib.import_module("media.loader")
        # Call the private letterbox method directly with a test image
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        result = None  # noqa: F841
        # Just verify the static method is accessible
        result = LoadImages._letterbox(img, new_size=640, stride=32)
        assert result.shape[0] % 32 == 0
        assert result.shape[1] % 32 == 0


# ---------------------------------------------------------------------------
# speed.calibration
# ---------------------------------------------------------------------------

class TestBevMetricCalibration:
    def _cal(self):
        from speed.calibration import BevMetricCalibration
        return BevMetricCalibration(canvas_w=640, canvas_h=480, road_width_m=7.0)

    def test_scale_factor(self):
        cal = self._cal()
        # road_width_m / (0.6 * canvas_w) = 7 / 384 ≈ 0.01823
        assert abs(cal.m_per_px - 7.0 / (0.6 * 640)) < 1e-9

    def test_origin_at_bottom_centre(self):
        cal = self._cal()
        x_m, y_m = cal.px_to_m(320, 480)   # bottom-centre pixel
        assert abs(x_m) < 1e-9              # no lateral offset
        assert abs(y_m) < 1e-9              # zero depth

    def test_roundtrip(self):
        cal = self._cal()
        for px, py in [(0, 0), (640, 480), (200, 300), (500, 100)]:
            x_m, y_m = cal.px_to_m(px, py)
            px2, py2 = cal.m_to_px(x_m, y_m)
            assert abs(px2 - px) < 1e-6
            assert abs(py2 - py) < 1e-6

    def test_forward_is_positive_y(self):
        """Pixels near the top of the canvas are further away → larger y_m."""
        cal = self._cal()
        _, y_near = cal.px_to_m(320, 460)   # near bottom (close)
        _, y_far = cal.px_to_m(320, 50)     # near top (far)
        assert y_far > y_near


# ---------------------------------------------------------------------------
# speed.kalman_ca
# ---------------------------------------------------------------------------

class TestCAKalmanFilter:
    def _filter(self, dt=1/30):
        from speed.kalman_ca import CAKalmanFilter
        return CAKalmanFilter(0.0, 0.0, dt=dt, sigma_a=2.0, sigma_obs=1.5)

    def test_initial_speed_is_zero(self):
        kf = self._filter()
        assert kf.speed_mps == 0.0
        assert kf.speed_kmh == 0.0

    def test_predict_increments_state(self):
        kf = self._filter()
        x_before = kf.x.copy()
        kf.predict()
        # After one predict with zero initial velocity, position unchanged
        assert np.allclose(kf.x[:2], x_before[:2], atol=1e-9)

    def test_velocity_converges(self):
        """Feed 30 frames at constant velocity; estimated speed should converge."""
        import numpy as np
        from speed.kalman_ca import CAKalmanFilter
        dt = 1 / 30
        kf = CAKalmanFilter(0.0, 0.0, dt=dt, sigma_a=2.0, sigma_obs=0.5)
        true_vx, true_vy = 10.0, 5.0  # m/s (~42 km/h)
        for i in range(1, 60):
            px = true_vx * i * dt
            py = true_vy * i * dt
            kf.predict()
            kf.update(np.array([px, py]))
        speed_est = kf.speed_mps
        speed_true = np.sqrt(true_vx**2 + true_vy**2)
        assert abs(speed_est - speed_true) < 2.0  # within 2 m/s after 60 frames

    def test_F_shape(self):
        kf = self._filter()
        assert kf.F.shape == (6, 6)

    def test_Q_positive_semidefinite(self):
        kf = self._filter()
        eigvals = np.linalg.eigvalsh(kf.Q)
        assert (eigvals >= -1e-10).all()

    def test_P_positive_definite(self):
        kf = self._filter()
        kf.predict()
        kf.update(np.array([1.0, 1.0]))
        eigvals = np.linalg.eigvalsh(kf.P)
        assert (eigvals > 0).all()

    def test_joseph_form_symmetry(self):
        """Covariance must remain symmetric after updates."""
        kf = self._filter()
        for _ in range(10):
            kf.predict()
            kf.update(np.random.randn(2))
        assert np.allclose(kf.P, kf.P.T, atol=1e-10)


# ---------------------------------------------------------------------------
# speed.estimator
# ---------------------------------------------------------------------------

class TestSpeedEstimator:
    def _estimator(self, fps=30.0):
        from speed.calibration import BevMetricCalibration
        from speed.estimator import SpeedEstimator
        cal = BevMetricCalibration(640, 480)
        return SpeedEstimator(cal, fps=fps, sigma_a=2.0, sigma_obs=1.5, ema_alpha=0.5)

    def _bev_pts(self, x=320, y=240, tid=1):
        return np.array([[x, y, tid]], dtype=np.float32)

    def test_empty_input(self):
        est = self._estimator()
        result = est.update(np.empty((0, 3)))
        assert result == {}

    def test_first_frame_speed_zero(self):
        est = self._estimator()
        speeds = est.update(self._bev_pts())
        assert 1 in speeds
        assert speeds[1] == 0.0  # no prior velocity on first frame

    def test_stationary_speed_near_zero(self):
        """Stationary object should converge to ~0 km/h."""
        est = self._estimator()
        for _ in range(30):
            speeds = est.update(self._bev_pts(x=320, y=240, tid=1))
        assert speeds[1] < 5.0  # < 5 km/h for stationary

    def test_stale_track_pruned(self):
        from speed.estimator import _STALE_TTL
        est = self._estimator()
        est.update(self._bev_pts(tid=99))
        for _ in range(_STALE_TTL + 1):
            est.update(np.empty((0, 3)))
        assert 99 not in est.active_track_ids()

    def test_reset_clears_state(self):
        est = self._estimator()
        est.update(self._bev_pts())
        est.reset()
        assert len(est.active_track_ids()) == 0

    def test_invalid_fps_raises(self):
        from speed.calibration import BevMetricCalibration
        from speed.estimator import SpeedEstimator
        cal = BevMetricCalibration(640, 480)
        with pytest.raises(ValueError):
            SpeedEstimator(cal, fps=0)


# ---------------------------------------------------------------------------
# pipeline.output  (TrackState / build_track_states)
# ---------------------------------------------------------------------------

class TestPipelineOutput:
    def _setup(self):
        from speed.calibration import BevMetricCalibration
        from speed.estimator import SpeedEstimator
        cal = BevMetricCalibration(640, 480)
        est = SpeedEstimator(cal, fps=30.0)
        return cal, est

    def _bev_pts(self, rows):
        return np.array(rows, dtype=np.float32)

    def test_empty_returns_empty_list(self):
        from pipeline.output import build_track_states
        cal, est = self._setup()
        states = build_track_states(np.empty((0, 3)), cal, est, frame=0)
        assert states == []

    def test_fields_present(self):
        from pipeline.output import build_track_states, TrackState
        cal, est = self._setup()
        bev = self._bev_pts([[320, 240, 7]])
        est.update(bev)
        states = build_track_states(bev, cal, est, frame=5)
        assert len(states) == 1
        s = states[0]
        assert isinstance(s, TrackState)
        assert s.track_id == 7
        assert s.frame == 5
        # bev pixel position should be preserved
        assert abs(s.bev_x - 320) < 0.01
        assert abs(s.bev_y - 240) < 0.01

    def test_metric_position_consistent_with_calibration(self):
        from pipeline.output import build_track_states
        cal, est = self._setup()
        bev = self._bev_pts([[400, 100, 1]])
        est.update(bev)
        states = build_track_states(bev, cal, est, frame=0)
        s = states[0]
        expected_x, expected_y = cal.px_to_m(400, 100)
        assert abs(s.x_m - expected_x) < 0.01
        assert abs(s.y_m - expected_y) < 0.01

    def test_velocity_zero_on_first_frame(self):
        """First observation: filter not yet predicted — velocity should be 0."""
        from pipeline.output import build_track_states
        cal, est = self._setup()
        bev = self._bev_pts([[320, 240, 3]])
        est.update(bev)
        states = build_track_states(bev, cal, est, frame=0)
        s = states[0]
        assert s.vx_mps == 0.0
        assert s.vy_mps == 0.0

    def test_velocity_nonzero_after_motion(self):
        """After several frames of motion the Kalman vx/vy should be nonzero."""
        from pipeline.output import build_track_states
        cal, est = self._setup()
        for i in range(30):
            bev = self._bev_pts([[320 + i * 5, 240, 2]])
            est.update(bev)
        states = build_track_states(bev, cal, est, frame=30)
        s = states[0]
        assert abs(s.vx_mps) > 0.1  # moving laterally

    def test_to_dict_serialisable(self):
        import json
        from pipeline.output import build_track_states
        cal, est = self._setup()
        bev = self._bev_pts([[300, 200, 5]])
        est.update(bev)
        states = build_track_states(bev, cal, est, frame=1)
        d = states[0].to_dict()
        # All fields must survive a JSON round-trip
        dumped = json.dumps(d)
        loaded = json.loads(dumped)
        assert loaded["track_id"] == 5
        for key in ("bev_x", "bev_y", "x_m", "y_m", "vx_mps", "vy_mps", "speed_kmh"):
            assert key in loaded

    def test_multiple_tracks(self):
        from pipeline.output import build_track_states
        cal, est = self._setup()
        bev = self._bev_pts([[100, 200, 10], [400, 300, 20], [500, 100, 30]])
        est.update(bev)
        states = build_track_states(bev, cal, est, frame=0)
        assert len(states) == 3
        ids = {s.track_id for s in states}
        assert ids == {10, 20, 30}

    def test_no_speed_estimator(self):
        """Without a speed estimator, velocity fields default to 0."""
        from pipeline.output import build_track_states
        from speed.calibration import BevMetricCalibration
        cal = BevMetricCalibration(640, 480)
        bev = self._bev_pts([[320, 200, 1]])
        states = build_track_states(bev, cal, speed_estimator=None, frame=0)
        s = states[0]
        assert s.vx_mps == 0.0
        assert s.vy_mps == 0.0
        assert s.speed_kmh == 0.0


# ---------------------------------------------------------------------------
# nearmiss.adapter
# ---------------------------------------------------------------------------

class TestNearMissAdapter:
    def _states(self):
        from pipeline.output import TrackState
        return [
            TrackState(
                track_id=1,
                frame=0,
                bev_x=320.0,
                bev_y=200.0,
                x_m=0.0,
                y_m=15.0,
                vx_mps=0.0,
                vy_mps=8.0,
                speed_kmh=28.8,
            ),
            TrackState(
                track_id=2,
                frame=0,
                bev_x=360.0,
                bev_y=220.0,
                x_m=1.5,
                y_m=11.0,
                vx_mps=-0.2,
                vy_mps=5.5,
                speed_kmh=19.9,
            ),
        ]

    def test_empty_returns_empty_dict(self):
        from nearmiss import NearMissAdapter
        adapter = NearMissAdapter(fps=30.0, num_samples=8)
        out = adapter.update([])
        assert out == {}

    def test_returns_result_for_each_track(self):
        from nearmiss import NearMissAdapter
        adapter = NearMissAdapter(fps=30.0, num_samples=8)
        states = self._states()
        out = adapter.update(states)
        assert set(out.keys()) == {1, 2}

    def test_ponm_in_unit_interval(self):
        from nearmiss import NearMissAdapter
        adapter = NearMissAdapter(fps=30.0, num_samples=8)
        out = adapter.update(self._states())
        for r in out.values():
            assert 0.0 <= r.ponm <= 1.0

    def test_risk_level_is_valid_enum(self):
        from nearmiss import NearMissAdapter
        from Utils.config import RiskLevel
        adapter = NearMissAdapter(fps=30.0, num_samples=8)
        out = adapter.update(self._states())
        for r in out.values():
            assert isinstance(r.risk_level, RiskLevel)

    def test_reset_clears_frame_counter(self):
        from nearmiss import NearMissAdapter
        adapter = NearMissAdapter(fps=30.0, num_samples=8)
        adapter.update(self._states())
        assert adapter._frame_counter == 1
        adapter.reset()
        assert adapter._frame_counter == 0

    def test_track_state_to_dict_with_near_miss(self):
        from nearmiss import NearMissResult
        from Utils.config import RiskLevel
        from Algorithm.near_miss_predictor import ConflictType
        from pipeline.output import TrackState

        nm = NearMissResult(
            track_id=11,
            risk_level=RiskLevel.WARNING,
            ponm=0.42,
            conflict_type=ConflictType.LANE_CHANGE,
            ttc=2.35,
            drac=1.20,
            is_near_miss=False,
            warning_message="PoNM: 0.42",
        )
        s = TrackState(
            track_id=11,
            frame=3,
            bev_x=250.0,
            bev_y=180.0,
            x_m=-0.8,
            y_m=13.2,
            vx_mps=0.1,
            vy_mps=6.4,
            speed_kmh=23.1,
            near_miss=nm,
        )
        d = s.to_dict()
        assert d["risk_level"] == "WARNING"
        assert d["conflict"] == "lane_change"
        assert d["ponm"] == pytest.approx(0.42, abs=1e-4)
        assert d["is_near_miss"] is False


# ---------------------------------------------------------------------------
# pipeline.jsonl_visualizer
# ---------------------------------------------------------------------------

class TestJsonlVisualizer:
    def test_render_dashboard_frame_shape(self):
        from pipeline.jsonl_visualizer import render_dashboard_frame

        frame = {
            "frame": 10,
            "tracks": [
                {
                    "track_id": 1,
                    "x_m": 0.5,
                    "y_m": 20.0,
                    "vx_mps": 0.1,
                    "vy_mps": -1.5,
                    "speed_kmh": 5.5,
                    "risk_level": "WARNING",
                    "ponm": 0.44,
                    "conflict": "lane_change",
                    "ttc": 2.4,
                },
                {
                    "track_id": 2,
                    "x_m": -1.2,
                    "y_m": 32.0,
                    "vx_mps": -0.2,
                    "vy_mps": -2.1,
                    "speed_kmh": 7.8,
                    "risk_level": "SAFE",
                    "ponm": 0.01,
                    "conflict": "none",
                    "ttc": 12.0,
                },
            ],
        }

        out = render_dashboard_frame(frame, width=1280, height=720)
        assert out.shape == (720, 1280, 3)
        assert out.dtype == np.uint8

    def test_estimate_ego_state_finite(self):
        from pipeline.jsonl_visualizer import estimate_ego_state

        tracks = [
            {"vx_mps": 0.2, "vy_mps": -2.0},
            {"vx_mps": -0.1, "vy_mps": -1.8},
            {"vx_mps": 0.0, "vy_mps": -2.2},
        ]
        ego = estimate_ego_state(tracks)
        assert np.isfinite(ego.vx_mps)
        assert np.isfinite(ego.vy_mps)
        assert np.isfinite(ego.speed_kmh)
        assert ego.speed_kmh >= 0.0

    def test_nearest_track_returns_min_distance_track(self):
        from pipeline.jsonl_visualizer import nearest_track

        tracks = [
            {"track_id": 10, "x_m": 4.0, "y_m": 6.0},
            {"track_id": 11, "x_m": 0.5, "y_m": 2.0},
            {"track_id": 12, "x_m": -1.0, "y_m": 3.5},
        ]
        n = nearest_track(tracks)
        assert n is not None
        assert int(n["track_id"]) == 11
