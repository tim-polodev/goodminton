"""Tests for multimodal active-playtime segmentation, heatmap filtering, HUD, and trim-idle."""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path

import cv2
import numpy as np
from typer.testing import CliRunner

from goodminton.analytics.playtime import (
    cumulative_playtime_at,
    detect_playtime,
    filter_active_frames,
    is_timestamp_in_playtime,
)
from goodminton.cli import app
from goodminton.core.types import (
    FramePlayers,
    MatchAnalysis,
    PlayerDetection,
    PlaytimeSegment,
    ShuttlePoint,
    VideoMetadata,
)
from goodminton.video.reader import probe_video
from goodminton.viz.export import export_match_analysis
from goodminton.viz.heatmap import _compute_slot_stats, render_player_heatmap
from goodminton.viz.renderer import _draw_playtime_badge, export_playtime_video
from tests.test_calibration import make_synthetic_rear_camera_cal


def _make_synthetic_audio(duration_s: float, hit_times: list[float], sr: int = 48000) -> np.ndarray:
    """Create low-noise PCM with crisp 3.5 kHz racket-hit transients at `hit_times`."""
    rng = np.random.default_rng(42)
    n = int(round(duration_s * sr))
    pcm = rng.normal(0.0, 0.002, size=n).astype(np.float32)
    imp_len = int(0.025 * sr)
    t_imp = np.arange(imp_len, dtype=np.float64) / sr
    burst = (0.45 * np.sin(2.0 * np.pi * 3500.0 * t_imp) * np.exp(-t_imp / 0.005)).astype(np.float32)
    for ht in hit_times:
        i0 = int(round(ht * sr))
        i1 = min(n, i0 + imp_len)
        if 0 <= i0 < i1:
            pcm[i0:i1] += burst[: i1 - i0]
    return pcm


def _make_synthetic_frames(
    duration_s: float,
    fps: float,
    active_windows: list[tuple[float, float]],
) -> list[FramePlayers]:
    """Generate 4-player FramePlayers with high movement inside `active_windows` and calm idle elsewhere."""
    n = int(round(duration_s * fps))
    out: list[FramePlayers] = []
    for i in range(n):
        ts = i / fps
        active = any(a <= ts <= b for a, b in active_windows)
        if active:
            spd = 2.4
            dx = 1.4 * np.sin(2.0 * np.pi * 0.9 * ts)
            dy = 1.2 * np.cos(2.0 * np.pi * 0.8 * ts)
        else:
            spd = 0.25
            dx = 0.05 * np.sin(0.4 * ts)
            dy = 0.05 * np.cos(0.4 * ts)

        players = [
            PlayerDetection(
                track_id=1,
                team="near",
                slot_label="Near-1",
                bbox_xyxy=(180.0, 1000.0, 260.0, 1280.0),
                confidence=0.9,
                court_xy=(1.5 + dx, 2.5 + dy),
                speed_mps=spd,
            ),
            PlayerDetection(
                track_id=2,
                team="near",
                slot_label="Near-2",
                bbox_xyxy=(560.0, 1000.0, 640.0, 1280.0),
                confidence=0.9,
                court_xy=(4.5 - dx, 3.0 - dy),
                speed_mps=spd * 0.9,
            ),
            PlayerDetection(
                track_id=3,
                team="far",
                slot_label="Far-1",
                bbox_xyxy=(280.0, 420.0, 340.0, 560.0),
                confidence=0.88,
                court_xy=(1.6 - dx, 10.2 - dy),
                speed_mps=spd * 0.95,
            ),
            PlayerDetection(
                track_id=4,
                team="far",
                slot_label="Far-2",
                bbox_xyxy=(600.0, 420.0, 660.0, 560.0),
                confidence=0.88,
                court_xy=(4.6 + dx, 10.8 + dy),
                speed_mps=spd * 0.85,
            ),
        ]
        out.append(FramePlayers(frame_idx=i, timestamp_s=round(ts, 4), players=players))
    return out


def test_detect_playtime_tier1_rejects_idle_tossback() -> None:
    duration_s = 26.0
    fps = 30.0
    rally_windows = [(3.0, 8.0), (14.5, 20.5)]
    hits = [3.1, 4.0, 4.9, 5.8, 6.7, 7.6, 14.6, 15.5, 16.4, 17.3, 18.2, 19.1, 20.0]
    tossback_window = (9.8, 10.7)  # Idle pass-back: shuttle visible, no audio hits, calm players

    frames = _make_synthetic_frames(duration_s, fps, rally_windows)
    pcm = _make_synthetic_audio(duration_s, hits)
    shuttle = [
        ShuttlePoint(
            frame_idx=fp.frame_idx,
            timestamp_s=fp.timestamp_s,
            x=500.0,
            y=800.0,
            confidence=0.9,
            visible=(
                any(a <= fp.timestamp_s <= b for a, b in rally_windows)
                or (tossback_window[0] <= fp.timestamp_s <= tossback_window[1])
            ),
        )
        for fp in frames
    ]

    res = detect_playtime(frames, shuttle_track=shuttle, audio_pcm=pcm, audio_sr=48000)
    assert res.method == "tier1_full"
    assert len(res.segments) == 2
    assert abs(res.segments[0].start_s - 3.0) <= 1.0
    assert abs(res.segments[0].end_s - 8.0) <= 1.0
    assert abs(res.segments[1].start_s - 14.5) <= 1.0
    assert abs(res.segments[1].end_s - 20.5) <= 1.0
    # Toss-back around t=10s must not be included
    assert not is_timestamp_in_playtime(10.2, res.segments)
    assert 9.0 <= res.total_playtime_s <= 13.0


def test_detect_playtime_tier2_5fps_no_shuttle() -> None:
    duration_s = 26.0
    rally_windows = [(3.0, 8.0), (14.5, 20.5)]
    hits = [3.1, 4.0, 4.9, 5.8, 6.7, 7.6, 14.6, 15.5, 16.4, 17.3, 18.2, 19.1, 20.0]
    frames_5fps = _make_synthetic_frames(duration_s, 5.0, rally_windows)
    pcm = _make_synthetic_audio(duration_s, hits)

    res = detect_playtime(frames_5fps, shuttle_track=[], audio_pcm=pcm, audio_sr=48000)
    assert res.method == "tier2_audio_player"
    assert len(res.segments) == 2
    assert 8.5 <= res.total_playtime_s <= 13.5


def test_detect_playtime_tier3_player_only_and_edge_cases() -> None:
    duration_s = 24.0
    rally_windows = [(3.0, 8.5), (14.0, 19.5)]
    frames = _make_synthetic_frames(duration_s, 5.0, rally_windows)

    res = detect_playtime(frames, shuttle_track=None, audio_pcm=None)
    assert res.method == "tier3_player_only"
    assert len(res.segments) == 2

    # Edge cases: empty, short, all-idle
    assert detect_playtime([]).segments == []
    short_frames = _make_synthetic_frames(0.8, 5.0, [(0.0, 0.8)])
    assert detect_playtime(short_frames).segments == []
    idle_frames = _make_synthetic_frames(15.0, 5.0, [])
    assert detect_playtime(idle_frames).segments == []


def test_heatmap_playtime_filtering_avoids_idle_jump_distance(tmp_path: Path) -> None:
    cal = make_synthetic_rear_camera_cal()
    meta = VideoMetadata(
        path="sample.mp4",
        width=cal.image_width,
        height=cal.image_height,
        coded_width=cal.image_width,
        coded_height=cal.image_height,
        fps=10.0,
        duration_s=10.0,
        nb_frames=100,
        has_audio=False,
    )
    # Two 2s rallies separated by 4s idle gap where Near-1 teleports across court (x=1 -> x=5)
    frames: list[FramePlayers] = []
    for i in range(100):
        ts = i * 0.1
        if 1.0 <= ts <= 3.0:
            x, y = 1.0, 2.0
        elif 7.0 <= ts <= 9.0:
            x, y = 5.0, 2.0
        else:
            x, y = 3.0, 3.5
        frames.append(
            FramePlayers(
                frame_idx=i,
                timestamp_s=round(ts, 2),
                players=[
                    PlayerDetection(
                        track_id=1,
                        team="near",
                        slot_label="Near-1",
                        bbox_xyxy=(180.0, 1000.0, 260.0, 1280.0),
                        confidence=0.9,
                        court_xy=(x, y),
                        speed_mps=1.5 if (1.0 <= ts <= 3.0 or 7.0 <= ts <= 9.0) else 0.1,
                    )
                ],
            )
        )

    segs = [
        PlaytimeSegment(segment_idx=0, start_s=1.0, end_s=3.0, duration_s=2.0, start_frame=10, end_frame=30),
        PlaytimeSegment(segment_idx=1, start_s=7.0, end_s=9.0, duration_s=2.0, start_frame=70, end_frame=90),
    ]
    analysis = MatchAnalysis(
        video=meta,
        calibration=cal,
        rally_count=0,
        final_score_near=0,
        final_score_far=0,
        frame_players=frames,
        playtime_segments=segs,
        total_playtime_s=4.0,
        total_idle_s=6.0,
        playtime_ratio=0.4,
        playtime_method="tier2_audio_player",
    )

    active = filter_active_frames(frames, segs)
    assert len(active) == 42  # 1.0..3.0 (21) + 7.0..9.0 (21)
    assert abs(cumulative_playtime_at(2.0, segs) - 1.0) < 1e-6
    assert abs(cumulative_playtime_at(5.0, segs) - 2.0) < 1e-6
    assert abs(cumulative_playtime_at(8.0, segs) - 3.0) < 1e-6

    # Segment-aware stats must NOT bridge the 4.0 m jump across the idle gap!
    stats_active = _compute_slot_stats(analysis, frame_players=active, playtime_segments=segs)
    assert stats_active["Near-1"]["distance_m"] == 0.0

    out_play = tmp_path / "hm_play.png"
    out_full = tmp_path / "hm_full.png"
    render_player_heatmap(analysis, out_play, playtime_only=True)
    render_player_heatmap(analysis, out_full, playtime_only=False)
    assert out_play.exists() and out_full.exists()
    # Different headers/distributions -> images differ
    img_p = cv2.imread(str(out_play))
    img_f = cv2.imread(str(out_full))
    assert img_p is not None and img_f is not None
    assert int(np.count_nonzero(np.any(img_p != img_f, axis=2))) > 500

    # Fallback when playtime_segments is empty
    analysis.playtime_segments = []
    out_fb = tmp_path / "hm_fb.png"
    render_player_heatmap(analysis, out_fb, playtime_only=True)
    assert out_fb.exists()

    # Export playtime.csv
    analysis.playtime_segments = segs
    exported = export_match_analysis(analysis, tmp_path / "exp")
    assert "playtime_csv" in exported
    with exported["playtime_csv"].open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 3


def test_playtime_badge_and_trim_idle_video_and_cli(tmp_path: Path) -> None:
    # 1. Badge rendering on both portrait and landscape frames
    for shape in ((1280, 720, 3), (720, 1280, 3)):
        img = np.zeros(shape, dtype=np.uint8)
        _draw_playtime_badge(img, True, 42.0, 120.0, 3, 10, top_y=24)
        assert int(np.max(img)) > 100

    # 2. Generate tiny 6s MP4 with audio via ffmpeg lavfi
    src_mp4 = tmp_path / "src.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:r=15:d=6",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=6",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src_mp4),
        ],
        check=True,
    )

    segs = [
        PlaytimeSegment(segment_idx=0, start_s=0.5, end_s=2.0, duration_s=1.5, start_frame=7, end_frame=30),
        PlaytimeSegment(segment_idx=1, start_s=3.5, end_s=5.0, duration_s=1.5, start_frame=52, end_frame=75),
    ]
    trimmed_mp4 = tmp_path / "trimmed.mp4"
    export_playtime_video(src_mp4, trimmed_mp4, segs, video_encoder="libx264", verbose=False)
    assert trimmed_mp4.exists()
    t_meta = probe_video(trimmed_mp4)
    assert t_meta.has_audio
    assert 2.6 <= t_meta.duration_s <= 3.4

    # 3. CLI smoke tests for heatmap --recompute-playtime and trim-idle (10s clip with >3s idle gap)
    src_10s = tmp_path / "src10.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:r=10:d=10",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src_10s),
        ],
        check=True,
    )
    cal = make_synthetic_rear_camera_cal()
    meta10 = probe_video(src_10s)
    frames = _make_synthetic_frames(10.0, 10.0, [(1.0, 3.0), (6.5, 8.5)])
    analysis = MatchAnalysis(
        video=meta10,
        calibration=cal,
        rally_count=0,
        final_score_near=0,
        final_score_far=0,
        frame_players=frames,
    )
    json_path = tmp_path / "match_analysis.json"
    json_path.write_text(analysis.model_dump_json(), encoding="utf-8")

    runner = CliRunner()
    res_hm = runner.invoke(
        app,
        [
            "heatmap",
            str(json_path),
            "--video",
            str(src_10s),
            "--recompute-playtime",
            "-o",
            str(tmp_path / "cli_hm.png"),
        ],
    )
    assert res_hm.exit_code == 0, res_hm.output
    assert (tmp_path / "cli_hm.png").exists()

    # Re-load JSON to verify playtime was persisted, then run trim-idle
    updated = MatchAnalysis.model_validate_json(json_path.read_text(encoding="utf-8"))
    assert len(updated.playtime_segments) == 2

    cli_trim_mp4 = tmp_path / "cli_trim.mp4"
    res_trim = runner.invoke(
        app,
        [
            "trim-idle",
            str(src_10s),
            str(json_path),
            "--encoder",
            "libx264",
            "-o",
            str(cli_trim_mp4),
        ],
    )
    assert res_trim.exit_code == 0, res_trim.output
    assert cli_trim_mp4.exists()
    assert probe_video(cli_trim_mp4).duration_s < 8.5
