"""Tests for native 16:9 TrackNetV3 bands, temporal/body gating, ballistic zig-zag removal, and 3D minimap shuttle."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from goodminton.calibration.geometry import pixel_to_court_xy, project_3d_to_pixel
from goodminton.core.types import FramePlayers, PlayerDetection, ShuttlePoint
from goodminton.physics.shuttle_3d import reconstruct_shuttle_3d_track, segment_shuttle_shots
from goodminton.physics.speed_3d import simulate_shuttle_3d
from goodminton.shuttle.postprocess import clean_shuttle_track
from goodminton.shuttle.tracker import (
    TN_H,
    TN_SEQ,
    TN_W,
    TrackNetV3OnnxTracker,
    _build_crop_bands,
    _extract_heatmap_peaks,
    _letterbox_patch,
    _patch_temporal_motion_p90,
)
from goodminton.viz.renderer import _draw_minimap
from tests.test_calibration import make_synthetic_rear_camera_cal


def test_native_16x9_bands_have_zero_padding() -> None:
    roi = (0, 0, 1080, 1920)
    bands = _build_crop_bands(roi, "native_16x9")
    assert len(bands) == 3
    dummy = np.zeros((1920, 1080, 3), dtype=np.uint8)
    for b in bands:
        x0, y0, x1, y1 = b
        assert (x1 - x0) == 1080
        assert (y1 - y0) == 608
        chw, meta = _letterbox_patch(dummy, b)
        assert chw.shape == (3, 288, 512)
        assert meta["pad_x"] == 0.0
        assert meta["pad_y"] == 0.0


def test_clean_shuttle_track_drops_orphan_flickers_and_bridges_arc() -> None:
    pts = [ShuttlePoint(frame_idx=i, timestamp_s=i / 30.0) for i in range(25)]

    # Continuous shuttle arc on frames 3..10 (with 1-frame gap at frame 6)
    for idx, (fx, fy) in [
        (3, (300, 900)),
        (4, (330, 880)),
        (5, (360, 865)),
        (7, (420, 845)),
        (8, (450, 840)),
        (9, (480, 842)),
    ]:
        pts[idx].visible = True
        pts[idx].x = float(fx)
        pts[idx].y = float(fy)
        pts[idx].confidence = 0.80

    # Isolated 1-frame racket flicker on frame 15 and weak 2-frame noise burst on frames 20..21
    pts[15].visible = True
    pts[15].x = 800.0
    pts[15].y = 1350.0
    pts[15].confidence = 0.85

    for idx in (20, 21):
        pts[idx].visible = True
        pts[idx].x = 150.0 + (idx - 20) * 10.0
        pts[idx].y = 1400.0
        pts[idx].confidence = 0.50

    cleaned = clean_shuttle_track(pts)
    assert cleaned[6].visible is True and cleaned[6].interpolated is True
    assert cleaned[15].visible is False
    assert cleaned[20].visible is False and cleaned[21].visible is False
    for idx in (3, 4, 5, 7, 8, 9):
        assert cleaned[idx].visible is True


def test_patch_temporal_motion_rejects_static_light_and_keeps_moving_shuttle(
    tmp_path: Path, monkeypatch
) -> None:
    h, w = 1920, 1080
    light_xy = (260, 700)
    shuttle_xys = [(400 + i * 28, 920) for i in range(TN_SEQ)]

    bg = np.full((h, w, 3), 35, dtype=np.uint8)
    cv2.circle(bg, light_xy, 5, (250, 250, 250), -1)

    frames: list[np.ndarray] = []
    for i in range(TN_SEQ):
        fr = bg.copy()
        cv2.circle(fr, shuttle_xys[i], 5, (245, 245, 245), -1)
        frames.append(fr)

    # Direct motion check on static light vs moving shuttle
    assert _patch_temporal_motion_p90(frames, 3, float(light_xy[0]), float(light_xy[1])) < 5.0
    assert (
        _patch_temporal_motion_p90(frames, 3, float(shuttle_xys[3][0]), float(shuttle_xys[3][1]))
        > 80.0
    )

    trk = TrackNetV3OnnxTracker(model_cache_dir=tmp_path, conf_threshold=0.42)
    trk._prepare_stream(bg, None)

    class _FakeSession:
        def get_inputs(self):
            return [type("In", (), {"name": "input"})()]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, *_args):
            return [np.zeros((1, TN_SEQ, TN_H, TN_W), dtype=np.float32)]

    trk._session = _FakeSession()
    trk._input_name = "input"

    # Confirm multi-peak extraction recovers both peaks cleanly
    meta = trk._bg_patches[1][1]
    hm_test = np.zeros((TN_H, TN_W), dtype=np.float32)
    lx = int(round(meta["pad_x"] + (light_xy[0] - meta["x0"]) * meta["scale"]))
    ly = int(round(meta["pad_y"] + (light_xy[1] - meta["y0"]) * meta["scale"]))
    sx = int(round(meta["pad_x"] + (shuttle_xys[0][0] - meta["x0"]) * meta["scale"]))
    sy = int(round(meta["pad_y"] + (shuttle_xys[0][1] - meta["y0"]) * meta["scale"]))
    hm_test[ly, lx] = 0.95
    hm_test[sy, sx] = 0.78
    peaks = _extract_heatmap_peaks(hm_test, meta, conf_thresh=0.42, max_peaks=4)
    assert len(peaks) == 2

    def _fake_infer(self, bg_chw, frames_chw):
        out = np.zeros((len(frames_chw), TN_H, TN_W), dtype=np.float32)
        bg_idx = -1
        for bi, (bpatch, _) in enumerate(self._bg_patches):
            if np.array_equal(bpatch, bg_chw):
                bg_idx = bi
                break
        if bg_idx == 1:
            m1 = self._bg_patches[1][1]
            for i in range(len(frames_chw)):
                px_l = int(round(m1["pad_x"] + (light_xy[0] - m1["x0"]) * m1["scale"]))
                py_l = int(round(m1["pad_y"] + (light_xy[1] - m1["y0"]) * m1["scale"]))
                px_s = int(round(m1["pad_x"] + (shuttle_xys[i][0] - m1["x0"]) * m1["scale"]))
                py_s = int(round(m1["pad_y"] + (shuttle_xys[i][1] - m1["y0"]) * m1["scale"]))
                out[i, py_l, px_l] = 0.95
                out[i, py_s, px_s] = 0.78
        return out

    monkeypatch.setattr(TrackNetV3OnnxTracker, "_infer_band_chunk", _fake_infer)

    pts = trk.process_frames_chunk(
        frames,
        list(range(TN_SEQ)),
        [i / 30.0 for i in range(TN_SEQ)],
        bg,
    )
    assert all(p.visible for p in pts)
    for i, p in enumerate(pts):
        assert abs(float(p.x) - shuttle_xys[i][0]) < 8.0
        assert abs(float(p.y) - shuttle_xys[i][1]) < 8.0


def test_clean_shuttle_track_removes_global_static_speck_and_player_racket_handle() -> None:
    n_frames = 120
    pts = [ShuttlePoint(frame_idx=i, timestamp_s=i / 30.0) for i in range(n_frames)]
    frame_players: list[FramePlayers] = []

    for f in range(n_frames):
        near_p = PlayerDetection(
            track_id=1,
            team="near",
            slot_label="Near-1",
            bbox_xyxy=(250.0, 1000.0, 430.0, 1460.0),
            confidence=0.9,
            court_xy=(2.0, 2.5),
            speed_mps=1.0,
            is_occluded=False,
        )
        frame_players.append(FramePlayers(frame_idx=f, timestamp_s=f / 30.0, players=[near_p]))

    # 1. Intermittent static floor speck bursts at (867, 1554) across the clip
    for f in list(range(10, 17)) + list(range(100, 107)):
        pts[f].visible = True
        pts[f].x = 867.0 + (0.2 if f % 2 else 0.0)
        pts[f].y = 1554.0
        pts[f].confidence = 0.50

    # 2. 12-frame moving white racket-handle false tracklet trapped inside Near-1 body bbox
    for k, f in enumerate(range(30, 42)):
        pts[f].visible = True
        pts[f].x = 300.0 + k * 6.0
        pts[f].y = 1180.0 + k * 4.0
        pts[f].confidence = 0.50 + 0.01 * k  # max 0.61

    # 3. Smooth diagonal shuttle flight (f=55..68) crossing smoothly through Near-1's upper/mid bbox
    for k, f in enumerate(range(55, 69)):
        pts[f].visible = True
        pts[f].x = 200.0 + k * 28.0
        pts[f].y = 1020.0 + k * 20.0
        pts[f].confidence = 0.72

    cleaned = clean_shuttle_track(pts, frame_players=frame_players)

    for f in list(range(10, 17)) + list(range(100, 107)):
        assert cleaned[f].visible is False, f"Static floor speck frame {f} should be cleared"

    for f in range(30, 42):
        assert cleaned[f].visible is False, f"Racket handle frame {f} should be cleared"

    for f in range(55, 69):
        assert cleaned[f].visible is True, f"Real shuttle flight frame {f} should be kept"


def test_clean_shuttle_track_eliminates_ping_pong_zigzag_and_detour_interp() -> None:
    pts = [ShuttlePoint(frame_idx=i, timestamp_s=i / 30.0) for i in range(60)]

    # Pattern 1: smooth flight with 1-frame outlier detour + missing gap (f=4..16)
    for f in range(4, 9):
        i = f - 4
        pts[f].visible = True
        pts[f].x = 464.0 - 14.0 * i
        pts[f].y = 880.0 + 3.0 * i
        pts[f].confidence = 0.76
    # Outlier on f=9, gap on f=10
    pts[9].visible = True
    pts[9].x = 525.0
    pts[9].y = 1078.0
    pts[9].confidence = 0.51
    for f in range(11, 17):
        i = f - 4
        pts[f].visible = True
        pts[f].x = 464.0 - 14.0 * i
        pts[f].y = 880.0 + 3.0 * i
        pts[f].confidence = 0.74

    # Pattern 2: alternating ping-pong between distraction (421, 1088) and smooth smash (f=30..41)
    for f in range(30, 42):
        if f in (32, 34):
            # Distraction steals two frames inside active shot window
            pts[f].visible = True
            pts[f].x = 421.7
            pts[f].y = 1088.6
            pts[f].confidence = 0.64
        else:
            k = f - 30
            pts[f].visible = True
            pts[f].x = 570.0 - 14.0 * k
            pts[f].y = 1010.0 - 6.0 * k
            pts[f].confidence = 0.75

    cleaned = clean_shuttle_track(pts)

    # Distraction points must NOT remain and smooth bridged flight should have 0 sharp zig-zags
    assert abs(float(cleaned[9].x) - 394.0) < 12.0 and abs(float(cleaned[9].y) - 895.0) < 12.0
    assert cleaned[10].visible is True and cleaned[10].interpolated is True
    for f in (32, 34):
        assert abs(float(cleaned[f].x) - (570.0 - 14.0 * (f - 30))) < 12.0
        assert abs(float(cleaned[f].y) - (1010.0 - 6.0 * (f - 30))) < 12.0

    vis = [p for p in cleaned if p.visible and p.x is not None]
    for i in range(1, len(vis) - 1):
        p0, p1, p2 = vis[i - 1], vis[i], vis[i + 1]
        if p1.frame_idx - p0.frame_idx == 1 and p2.frame_idx - p1.frame_idx == 1:
            v1 = np.array([float(p1.x) - float(p0.x), float(p1.y) - float(p0.y)])
            v2 = np.array([float(p2.x) - float(p1.x), float(p2.y) - float(p1.y)])
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n1 > 12.0 and n2 > 12.0:
                ang = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))))
                mid_dev = float(
                    np.linalg.norm(
                        np.array([float(p1.x), float(p1.y)])
                        - 0.5 * np.array([float(p0.x) + float(p2.x), float(p0.y) + float(p2.y)])
                    )
                )
                assert not (ang > 65.0 and mid_dev > 18.0), f"Zig-zag remained at frame {p1.frame_idx}"


def test_reconstruct_shuttle_3d_track_recovers_minimap_xy_and_height() -> None:
    cal = make_synthetic_rear_camera_cal()
    p0_gt = np.array([1.5, 2.0, 1.8], dtype=np.float64)
    v0_gt = np.array([2.4, 11.5, 9.5], dtype=np.float64)
    n_frames = 30
    times = np.arange(n_frames, dtype=np.float64) / 30.0
    pts3d_gt, _ = simulate_shuttle_3d(p0_gt, v0_gt, times, v_terminal=6.7, max_dt=0.005)
    uv_gt = project_3d_to_pixel(cal, pts3d_gt)

    shuttle_track = [
        ShuttlePoint(
            frame_idx=i,
            timestamp_s=round(float(times[i]), 4),
            x=round(float(uv_gt[i, 0]), 2),
            y=round(float(uv_gt[i, 1]), 2),
            confidence=0.82,
            visible=True,
        )
        for i in range(n_frames)
    ]

    p_end = pts3d_gt[-1]
    frame_players: list[FramePlayers] = []
    for i in range(n_frames):
        near_p = PlayerDetection(
            track_id=1,
            team="near",
            slot_label="Near-1",
            bbox_xyxy=(180.0, 1000.0, 280.0, 1300.0),
            confidence=0.9,
            court_xy=(float(p0_gt[0]), float(p0_gt[1])),
            speed_mps=0.5,
        )
        far_p = PlayerDetection(
            track_id=3,
            team="far",
            slot_label="Far-2",
            bbox_xyxy=(600.0, 400.0, 680.0, 540.0),
            confidence=0.85,
            court_xy=(float(p_end[0]), float(p_end[1])),
            speed_mps=0.5,
        )
        frame_players.append(
            FramePlayers(
                frame_idx=i,
                timestamp_s=round(float(times[i]), 4),
                players=[near_p, far_p],
            )
        )

    recon = reconstruct_shuttle_3d_track(shuttle_track, frame_players, cal, v_terminal=6.7)
    with_3d = [sp for sp in recon if sp.court_xy is not None and sp.height_m is not None]
    assert len(with_3d) >= int(0.9 * n_frames)

    xy_errs = [
        float(np.hypot(sp.court_xy[0] - pts3d_gt[sp.frame_idx, 0], sp.court_xy[1] - pts3d_gt[sp.frame_idx, 1]))  # type: ignore[index]
        for sp in with_3d
    ]
    assert float(np.median(xy_errs)) < 0.50
    max_z_gt = float(np.max(pts3d_gt[:, 2]))
    max_z_est = max(float(sp.height_m) for sp in with_3d if sp.height_m is not None)
    assert abs(max_z_est - max_z_gt) < 0.80


def test_minimap_draws_shuttle_dot_and_trail() -> None:
    canvas = np.zeros((1920, 1080, 3), dtype=np.uint8)
    players = [
        PlayerDetection(
            track_id=1,
            team="near",
            slot_label="Near-1",
            bbox_xyxy=(200.0, 1100.0, 340.0, 1450.0),
            confidence=0.9,
            court_xy=(1.5, 2.5),
            speed_mps=1.2,
        )
    ]
    _draw_minimap(
        canvas,
        players,
        active_shot=None,
        player_names={"Near-1": "Alice"},
        top_y=24,
        shuttle_trail=[(3.0, 6.5, 3.0), (3.1, 7.6, 2.6)],
    )
    # Minimap top-right corner box contains bright yellow shuttle pixels (BGR: B<40, G>220, R>220)
    map_region = canvas[24:500, 820:1064]
    yellow = (map_region[:, :, 0] < 40) & (map_region[:, :, 1] > 220) & (map_region[:, :, 2] > 220)
    assert int(np.sum(yellow)) >= 8


def _make_player_det(cal, tid: int, team: str, label: str, x: float, y: float) -> PlayerDetection:
    foot = project_3d_to_pixel(cal, np.array([[x, y, 0.0]], dtype=np.float64))[0]
    head = project_3d_to_pixel(cal, np.array([[x, y, 1.75]], dtype=np.float64))[0]
    bh = max(40.0, float(foot[1] - head[1]))
    bw = 0.38 * bh
    cx = float(0.5 * (foot[0] + head[0]))
    return PlayerDetection(
        track_id=tid,
        team=team,
        slot_label=label,
        bbox_xyxy=(cx - bw / 2.0, float(head[1]), cx + bw / 2.0, float(foot[1])),
        confidence=0.9,
        court_xy=(float(x), float(y)),
        speed_mps=0.5,
    )


def test_reconstruct_shuttle_3d_ignores_near_player_ray_occlusion() -> None:
    cal = make_synthetic_rear_camera_cal()
    fps = 30.0

    t1 = np.arange(25, dtype=np.float64) / fps
    pts1, _ = simulate_shuttle_3d(
        np.array([2.2, 2.2, 1.8]), np.array([1.2, 11.5, 8.8]), t1, v_terminal=6.7, max_dt=0.005
    )
    uv1 = project_3d_to_pixel(cal, pts1)

    t2 = np.arange(22, dtype=np.float64) / fps
    p2_start = np.array([pts1[-1, 0], pts1[-1, 1], max(1.6, float(pts1[-1, 2]))], dtype=np.float64)
    pts2, _ = simulate_shuttle_3d(
        p2_start, np.array([-1.0, -11.5, 7.8]), t2, v_terminal=6.7, max_dt=0.005
    )
    uv2 = project_3d_to_pixel(cal, pts2)

    # Place a Near decoy right on the camera ray from the Far endpoint of Shot 1
    decoy_xy = pixel_to_court_xy(cal, float(uv1[-1, 0]), float(uv1[-1, 1]), z=max(0.8, float(pts1[-1, 2])))
    assert decoy_xy is not None

    shuttle_track: list[ShuttlePoint] = []
    frame_players: list[FramePlayers] = []
    for i in range(25):
        shuttle_track.append(
            ShuttlePoint(
                frame_idx=i,
                timestamp_s=round(i / fps, 4),
                x=round(float(uv1[i, 0]), 2),
                y=round(float(uv1[i, 1]), 2),
                confidence=0.82,
                visible=True,
            )
        )
        frame_players.append(
            FramePlayers(
                frame_idx=i,
                timestamp_s=round(i / fps, 4),
                players=[
                    _make_player_det(cal, 1, "near", "Near-1", 2.2, 2.2),
                    _make_player_det(cal, 2, "near", "Near-2", float(decoy_xy[0]), float(decoy_xy[1])),
                    _make_player_det(cal, 3, "far", "Far-1", float(pts1[-1, 0]), float(pts1[-1, 1])),
                ],
            )
        )

    # Gap of 5 frames cleanly separates shots while remaining in the same rally
    offset = 30
    for f in range(25, offset):
        shuttle_track.append(ShuttlePoint(frame_idx=f, timestamp_s=round(f / fps, 4), visible=False))
        frame_players.append(
            FramePlayers(
                frame_idx=f,
                timestamp_s=round(f / fps, 4),
                players=[
                    _make_player_det(cal, 1, "near", "Near-1", float(pts2[-1, 0]), float(pts2[-1, 1])),
                    _make_player_det(cal, 2, "near", "Near-2", float(decoy_xy[0]), float(decoy_xy[1])),
                    _make_player_det(cal, 3, "far", "Far-1", float(p2_start[0]), float(p2_start[1])),
                ],
            )
        )

    for j in range(len(t2)):
        f = offset + j
        shuttle_track.append(
            ShuttlePoint(
                frame_idx=f,
                timestamp_s=round(f / fps, 4),
                x=round(float(uv2[j, 0]), 2),
                y=round(float(uv2[j, 1]), 2),
                confidence=0.82,
                visible=True,
            )
        )
        frame_players.append(
            FramePlayers(
                frame_idx=f,
                timestamp_s=round(f / fps, 4),
                players=[
                    _make_player_det(cal, 1, "near", "Near-1", float(pts2[-1, 0]), float(pts2[-1, 1])),
                    _make_player_det(cal, 2, "near", "Near-2", float(decoy_xy[0]), float(decoy_xy[1])),
                    _make_player_det(cal, 3, "far", "Far-1", float(p2_start[0]), float(p2_start[1])),
                ],
            )
        )

    recon = reconstruct_shuttle_3d_track(shuttle_track, frame_players, cal, v_terminal=6.7)
    s1 = [sp for sp in recon[:25] if sp.court_xy is not None]
    s2 = [sp for sp in recon[offset:] if sp.court_xy is not None]
    assert len(s1) == 25 and len(s2) == len(t2)
    assert s1[0].court_xy[1] < 6.7 < s1[-1].court_xy[1]  # type: ignore[index]
    assert s2[0].court_xy[1] > 6.7 > s2[-1].court_xy[1]  # type: ignore[index]

    errs1 = [float(np.hypot(sp.court_xy[0] - pts1[sp.frame_idx, 0], sp.court_xy[1] - pts1[sp.frame_idx, 1])) for sp in s1]  # type: ignore[index]
    errs2 = [float(np.hypot(sp.court_xy[0] - pts2[sp.frame_idx - offset, 0], sp.court_xy[1] - pts2[sp.frame_idx - offset, 1])) for sp in s2]  # type: ignore[index]
    assert float(np.median(errs1)) < 0.70
    assert float(np.median(errs2)) < 0.70


def test_reconstruct_shuttle_3d_splits_and_alternates_multi_shot_rally() -> None:
    cal = make_synthetic_rear_camera_cal()
    fps = 30.0

    t1 = np.arange(28, dtype=np.float64) / fps
    pts1, _ = simulate_shuttle_3d(
        np.array([2.0, 2.3, 1.5]), np.array([2.2, 16.0, 9.2]), t1, v_terminal=6.7, max_dt=0.005
    )
    t2 = np.arange(1, 22, dtype=np.float64) / fps
    pts2, _ = simulate_shuttle_3d(
        pts1[-1], np.array([-3.5, -19.0, 7.2]), t2, v_terminal=6.7, max_dt=0.005
    )

    pts_all = np.vstack([pts1, pts2])
    uv_all = project_3d_to_pixel(cal, pts_all)
    n_total = len(pts_all)

    shuttle_track = [
        ShuttlePoint(
            frame_idx=i,
            timestamp_s=round(i / fps, 4),
            x=round(float(uv_all[i, 0]), 2),
            y=round(float(uv_all[i, 1]), 2),
            confidence=0.84,
            visible=True,
        )
        for i in range(n_total)
    ]
    frame_players = [
        FramePlayers(
            frame_idx=i,
            timestamp_s=round(i / fps, 4),
            players=[
                _make_player_det(cal, 1, "near", "Near-1", 2.0, 2.3),
                _make_player_det(cal, 2, "near", "Near-2", float(pts2[-1, 0]), float(pts2[-1, 1])),
                _make_player_det(cal, 3, "far", "Far-1", float(pts1[-1, 0]), float(pts1[-1, 1])),
            ],
        )
        for i in range(n_total)
    ]

    shots = segment_shuttle_shots(shuttle_track)
    assert len(shots) == 2

    recon = reconstruct_shuttle_3d_track(shuttle_track, frame_players, cal, v_terminal=6.7)
    recon_shots = segment_shuttle_shots(recon)
    assert len(recon_shots) == 2
    y_s1 = [p.court_xy[1] for p in recon_shots[0] if p.court_xy is not None]
    y_s2 = [p.court_xy[1] for p in recon_shots[1] if p.court_xy is not None]
    assert y_s1[0] < 6.7 < y_s1[-1]
    assert y_s2[0] > 6.7 > y_s2[-1]


def test_reconstruct_shuttle_3d_merges_high_clear_apex_gap() -> None:
    cal = make_synthetic_rear_camera_cal()
    fps = 30.0
    t = np.arange(36, dtype=np.float64) / fps
    pts3d, _ = simulate_shuttle_3d(
        np.array([2.5, 2.0, 1.5]), np.array([0.8, 10.5, 13.5]), t, v_terminal=6.7, max_dt=0.005
    )
    uv = project_3d_to_pixel(cal, pts3d)

    shuttle_track: list[ShuttlePoint] = []
    frame_players: list[FramePlayers] = []
    for i in range(len(t)):
        # Simulate 8-frame ceiling glare gap around apex
        is_gap = 13 <= i <= 20
        shuttle_track.append(
            ShuttlePoint(
                frame_idx=i,
                timestamp_s=round(i / fps, 4),
                x=None if is_gap else round(float(uv[i, 0]), 2),
                y=None if is_gap else round(float(uv[i, 1]), 2),
                confidence=0.0 if is_gap else 0.80,
                visible=not is_gap,
            )
        )
        frame_players.append(
            FramePlayers(
                frame_idx=i,
                timestamp_s=round(i / fps, 4),
                players=[
                    _make_player_det(cal, 1, "near", "Near-1", 2.5, 2.0),
                    _make_player_det(cal, 3, "far", "Far-1", float(pts3d[-1, 0]), float(pts3d[-1, 1])),
                ],
            )
        )

    shots = segment_shuttle_shots(shuttle_track)
    assert len(shots) == 1

    recon = reconstruct_shuttle_3d_track(shuttle_track, frame_players, cal, v_terminal=6.7)
    ys = [p.court_xy[1] for p in recon if p.visible and p.court_xy is not None]
    assert len(ys) == len(t) - 8
    assert ys[0] < 6.7 < ys[-1]


def test_clean_shuttle_track_bridges_white_wall_ballistic_gap() -> None:
    pts = [ShuttlePoint(frame_idx=i, timestamp_s=i / 30.0) for i in range(34)]
    gt: dict[int, tuple[float, float]] = {}
    for f in range(4, 30):
        t = float(f - 4)
        gx = 260.0 + 18.0 * t - 0.12 * (t ** 2)
        gy = 920.0 - 11.0 * t + 0.48 * (t ** 2)
        gt[f] = (gx, gy)
        # 9-frame dropout (f=12..20) simulating shuttle passing across white wall
        if 12 <= f <= 20:
            continue
        pts[f].visible = True
        pts[f].x = round(gx, 2)
        pts[f].y = round(gy, 2)
        pts[f].confidence = 0.78

    cleaned = clean_shuttle_track(pts)
    errs: list[float] = []
    for f in range(12, 21):
        assert cleaned[f].visible is True
        assert cleaned[f].interpolated is True
        gx, gy = gt[f]
        errs.append(float(np.hypot(float(cleaned[f].x) - gx, float(cleaned[f].y) - gy)))
    assert float(np.median(errs)) < 4.0


def test_clean_shuttle_track_rejects_bridge_across_racket_hit_gap() -> None:
    pts = [ShuttlePoint(frame_idx=i, timestamp_s=i / 30.0) for i in range(32)]
    frame_players: list[FramePlayers] = []
    for f in range(32):
        pl = PlayerDetection(
            track_id=1,
            team="near",
            slot_label="Near-1",
            bbox_xyxy=(350.0, 900.0, 460.0, 1250.0),
            confidence=0.9,
            court_xy=(2.5, 3.0),
            speed_mps=1.0,
        )
        frame_players.append(FramePlayers(frame_idx=f, timestamp_s=f / 30.0, players=[pl]))

    # Falling incoming shot (f=4..11)
    for f in range(4, 12):
        k = float(f - 4)
        pts[f].visible = True
        pts[f].x = 300.0 + 10.0 * k
        pts[f].y = 880.0 + 14.0 * k
        pts[f].confidence = 0.80

    # Rising return shot after 6-frame hit gap (f=18..26)
    for f in range(18, 27):
        k = float(f - 18)
        pts[f].visible = True
        pts[f].x = 410.0 - 15.0 * k
        pts[f].y = 1020.0 - 20.0 * k
        pts[f].confidence = 0.80

    cleaned = clean_shuttle_track(pts, frame_players=frame_players)
    for f in range(12, 18):
        assert cleaned[f].visible is False


def test_corridor_weak_peak_rescue_over_white_background(
    tmp_path: Path, monkeypatch
) -> None:
    h, w = 1920, 1080
    bg = np.full((h, w, 3), 50, dtype=np.uint8)
    # Bright white wall band across middle frame region (distinct across the 3 crop bands)
    bg[650:1050, :, :] = 180
    shuttle_xys = [(280 + i * 28, 850 + i * 2) for i in range(TN_SEQ)]
    decoy_xy = (850, 860)
    static_xy = (500, 860)

    frames: list[np.ndarray] = []
    for i in range(TN_SEQ):
        fr = bg.copy()
        # High contrast before/after wall zone; low contrast (diff=9 < 16) in frames 3..5
        val = 189 if 3 <= i <= 5 else 240
        cv2.circle(fr, shuttle_xys[i], 5, (val, val, val), -1)
        # Moving out-of-corridor decoy has >25px contrast on frame 4 so temporal check alone won't stop it
        if i == 4:
            cv2.circle(fr, decoy_xy, 5, (235, 235, 235), -1)
        frames.append(fr)

    trk = TrackNetV3OnnxTracker(model_cache_dir=tmp_path, conf_threshold=0.42)
    trk._prepare_stream(bg, None)

    class _FakeSession:
        def get_inputs(self):
            return [type("In", (), {"name": "input"})()]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, *_args):
            return [np.zeros((1, TN_SEQ, TN_H, TN_W), dtype=np.float32)]

    trk._session = _FakeSession()
    trk._input_name = "input"

    def _fake_infer(self, bg_chw, frames_chw):
        out = np.zeros((len(frames_chw), TN_H, TN_W), dtype=np.float32)
        bg_idx = -1
        for bi, (bpatch, _) in enumerate(self._bg_patches):
            if np.array_equal(bpatch, bg_chw):
                bg_idx = bi
                break
        if bg_idx == 1:
            m1 = self._bg_patches[1][1]
            for i in range(len(frames_chw)):
                sx = int(round(m1["pad_x"] + (shuttle_xys[i][0] - m1["x0"]) * m1["scale"]))
                sy = int(round(m1["pad_y"] + (shuttle_xys[i][1] - m1["y0"]) * m1["scale"]))
                out[i, sy, sx] = 0.26 if 3 <= i <= 5 else 0.78
                if 3 <= i <= 5:
                    dx = int(round(m1["pad_x"] + (decoy_xy[0] - m1["x0"]) * m1["scale"]))
                    dy = int(round(m1["pad_y"] + (decoy_xy[1] - m1["y0"]) * m1["scale"]))
                    stx = int(round(m1["pad_x"] + (static_xy[0] - m1["x0"]) * m1["scale"]))
                    sty = int(round(m1["pad_y"] + (static_xy[1] - m1["y0"]) * m1["scale"]))
                    out[i, dy, dx] = 0.35
                    out[i, sty, stx] = 0.38
        return out

    monkeypatch.setattr(TrackNetV3OnnxTracker, "_infer_band_chunk", _fake_infer)

    pts = trk.process_frames_chunk(
        frames,
        list(range(TN_SEQ)),
        [i / 30.0 for i in range(TN_SEQ)],
        bg,
    )
    for i in (3, 4, 5):
        assert pts[i].visible is True
        assert pts[i].corridor_rescued is True
        assert abs(float(pts[i].x) - shuttle_xys[i][0]) < 8.0
        assert abs(float(pts[i].y) - shuttle_xys[i][1]) < 8.0

    cleaned = clean_shuttle_track(pts, min_conf=0.42)
    for i in (3, 4, 5):
        assert cleaned[i].visible is True
        assert cleaned[i].corridor_rescued is True


def test_ensure_tracknetv3_weights_checksum(tmp_path: Path, monkeypatch) -> None:
    import hashlib
    import io
    import urllib.request
    from goodminton.shuttle import tracker as trk_mod

    payload = b"tracknet-onnx-payload-" + (b"x" * 1_100_000)
    expected_sha = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(trk_mod, "TRACKNETV3_ONNX_SHA256", expected_sha)

    def _fake_urlopen(url: str, timeout: int = 120):
        return io.BytesIO(payload)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    out = trk_mod.ensure_tracknetv3_weights(tmp_path)
    assert out == tmp_path / "tracknet3_fp32.onnx"
    assert out.exists()

    # Cached valid file succeeds without re-downloading
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not download")),
    )
    assert trk_mod.ensure_tracknetv3_weights(tmp_path) == out

    # Tampered cached file raises RuntimeError
    out.write_bytes(b"corrupted" + (b"y" * 1_100_000))
    import pytest

    with pytest.raises(RuntimeError, match="SHA-256 verification"):
        trk_mod.ensure_tracknetv3_weights(tmp_path)

    # Hash mismatch during fresh download deletes .part and raises RuntimeError
    out.unlink()
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_a, **_kw: io.BytesIO(b"bad-download-bytes"),
    )
    with pytest.raises(RuntimeError, match="SHA-256 verification"):
        trk_mod.ensure_tracknetv3_weights(tmp_path)
    assert not (tmp_path / "tracknet3_fp32.onnx.part").exists()
    assert not out.exists()
