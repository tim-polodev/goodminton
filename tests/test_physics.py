"""Tests for audio onset peak detection and 3D aerodynamic drag speed recovery."""

from __future__ import annotations

import numpy as np

from goodminton.calibration.geometry import project_3d_to_pixel
from goodminton.core.types import HitEvent, ShuttlePoint
from goodminton.physics.speed_3d import estimate_shot_speed_3d, simulate_shuttle_3d
from goodminton.video.audio import detect_audio_hits
from tests.test_calibration import make_synthetic_rear_camera_cal


def test_detect_audio_hits_finds_synthetic_racket_pops() -> None:
    sr = 48000
    dur = 3.0
    rng = np.random.default_rng(42)
    pcm = 0.002 * rng.standard_normal(int(sr * dur)).astype(np.float32)

    expected_times = [0.55, 1.32, 2.18]
    for t in expected_times:
        idx = int(t * sr)
        burst_t = np.arange(0, int(0.025 * sr)) / sr
        pop = 0.45 * np.exp(-burst_t / 0.004) * np.sin(2 * np.pi * 3200 * burst_t)
        pcm[idx : idx + len(pop)] += pop.astype(np.float32)

    hits = detect_audio_hits(pcm, sr=sr, min_gap_s=0.22, prominence_sigma=3.0)
    assert len(hits) == len(expected_times)
    for h, gt_t in zip(hits, expected_times):
        assert abs(h.timestamp_s - gt_t) < 0.03


def test_drag_3d_solver_recovers_launch_speed() -> None:
    cal = make_synthetic_rear_camera_cal()
    p0 = np.array([2.2, 2.5, 2.1], dtype=np.float64)
    # ~180 km/h (50 m/s) drive/clear from Near to Far
    v0_gt = np.array([1.5, 48.0, 12.0], dtype=np.float64)
    gt_speed_kmh = float(np.linalg.norm(v0_gt) * 3.6)

    fps = 30.0
    times = np.arange(0, 18) / fps
    pts3, _ = simulate_shuttle_3d(p0, v0_gt, times, v_terminal=6.7)
    uv = project_3d_to_pixel(cal, pts3)

    shuttle_pts = [
        ShuttlePoint(
            frame_idx=100 + i,
            timestamp_s=10.0 + float(times[i]),
            x=float(uv[i, 0]),
            y=float(uv[i, 1]),
            confidence=0.95,
            visible=True,
        )
        for i in range(len(times))
    ]
    hit_start = HitEvent(
        hit_idx=0,
        frame_idx=100,
        timestamp_s=10.0,
        hitter_side="near",
        hitter_slot="Near-1",
        hit_pos_3d=(float(p0[0]), float(p0[1]), float(p0[2])),
        audio_matched=True,
        confidence=0.95,
    )
    end_p = pts3[-1]
    hit_end = HitEvent(
        hit_idx=1,
        frame_idx=100 + len(times) - 1,
        timestamp_s=10.0 + float(times[-1]),
        hitter_side="far",
        hitter_slot="Far-2",
        hit_pos_3d=(float(end_p[0]), float(end_p[1]), float(end_p[2])),
        audio_matched=True,
        confidence=0.95,
    )

    shot = estimate_shot_speed_3d(
        shot_idx=0,
        rally_idx=0,
        hit_start=hit_start,
        hit_end=hit_end,
        shuttle_points=shuttle_pts,
        calibration=cal,
    )
    assert shot.method == "tier2_drag3d"
    assert shot.launch_speed_kmh is not None
    assert abs(shot.launch_speed_kmh - gt_speed_kmh) / gt_speed_kmh < 0.06
    assert shot.reproj_error_px is not None and shot.reproj_error_px < 3.0
