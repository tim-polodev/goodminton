"""Tests for BWF court movement heatmap generation and standalone CLI command."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from typer.testing import CliRunner

from goodminton.cli import app
from goodminton.core.types import FramePlayers, MatchAnalysis, PlayerDetection, VideoMetadata
from goodminton.viz.heatmap import render_player_heatmap
from tests.test_calibration import make_synthetic_rear_camera_cal


def _make_sample_analysis(empty: bool = False) -> MatchAnalysis:
    cal = make_synthetic_rear_camera_cal()
    meta = VideoMetadata(
        path="sample.mp4",
        width=cal.image_width,
        height=cal.image_height,
        coded_width=cal.image_width,
        coded_height=cal.image_height,
        fps=30.0,
        duration_s=1.0,
        nb_frames=30,
        has_audio=False,
    )
    frame_players: list[FramePlayers] = []
    if not empty:
        for f_idx in range(30):
            ts = f_idx / 30.0
            t = f_idx / 29.0
            players = [
                PlayerDetection(
                    track_id=1,
                    team="near",
                    slot_label="Near-1",
                    bbox_xyxy=(180.0, 1000.0, 280.0, 1300.0),
                    confidence=0.9,
                    court_xy=(1.2 + 1.1 * t, 2.2 + 1.4 * np.sin(np.pi * t)),
                    speed_mps=2.4,
                    is_occluded=False,
                ),
                PlayerDetection(
                    track_id=2,
                    team="near",
                    slot_label="Near-2",
                    bbox_xyxy=(600.0, 1000.0, 700.0, 1300.0),
                    confidence=0.88,
                    court_xy=(4.8 - 0.8 * t, 3.8 - 0.7 * t),
                    speed_mps=1.7,
                    is_occluded=(f_idx % 7 == 0),
                ),
                PlayerDetection(
                    track_id=3,
                    team="far",
                    slot_label="Far-1",
                    bbox_xyxy=(280.0, 420.0, 340.0, 560.0),
                    confidence=0.85,
                    court_xy=(1.7 + 0.9 * t, 9.6 + 1.2 * t),
                    speed_mps=1.9,
                    is_occluded=False,
                ),
                PlayerDetection(
                    track_id=4,
                    team="far",
                    slot_label="Far-2",
                    bbox_xyxy=(620.0, 420.0, 680.0, 560.0),
                    confidence=0.82,
                    court_xy=(4.5 - 0.6 * t, 11.2 - 0.8 * t),
                    speed_mps=1.5,
                    is_occluded=(f_idx >= 20),
                ),
            ]
            frame_players.append(
                FramePlayers(frame_idx=f_idx, timestamp_s=ts, players=players)
            )

    return MatchAnalysis(
        video=meta,
        calibration=cal,
        rally_count=0,
        final_score_near=0,
        final_score_far=0,
        frame_players=frame_players,
        player_names={
            "Near-1": "Long",
            "Near-2": "Tung",
            "Far-1": "Tien",
            "Far-2": "Vu",
        },
    )


def test_render_player_heatmap_creates_valid_dashboard_and_splits(tmp_path: Path) -> None:
    analysis = _make_sample_analysis()
    out_png = tmp_path / "heatmap.png"

    outputs = render_player_heatmap(analysis, out_png, split_players=True)

    assert set(outputs.keys()) == {"combined", "all", "Near-1", "Near-2", "Far-1", "Far-2"}
    for path in outputs.values():
        assert path.exists() and path.stat().st_size > 1000
        img = cv2.imread(str(path))
        assert img is not None
        assert img.shape[0] > 400 and img.shape[1] > 250

    combined = cv2.imread(str(out_png))
    assert combined is not None
    # 5 horizontal court cards -> wide landscape dashboard
    assert combined.shape[1] >= 1400 and combined.shape[0] >= 600
    # Warm/cool heatmap colors present beyond flat grey/green background
    assert int(np.max(combined[:, :, 2])) > 180


def test_render_player_heatmap_handles_empty_frames(tmp_path: Path) -> None:
    analysis = _make_sample_analysis(empty=True)
    out_png = tmp_path / "empty_heatmap.png"

    outputs = render_player_heatmap(analysis, out_png)
    assert outputs["combined"] == out_png
    assert out_png.exists()
    img = cv2.imread(str(out_png))
    assert img is not None and img.shape[0] > 400


def test_heatmap_cli_generates_png_from_json(tmp_path: Path) -> None:
    analysis = _make_sample_analysis()
    json_path = tmp_path / "match_analysis.json"
    json_path.write_text(analysis.model_dump_json(), encoding="utf-8")
    out_png = tmp_path / "cli_heatmap.png"

    runner = CliRunner()
    res = runner.invoke(
        app,
        ["heatmap", str(json_path), "-o", str(out_png), "--near1", "Alice", "--sigma-m", "0.5"],
    )
    assert res.exit_code == 0, res.output
    assert out_png.exists()
    img = cv2.imread(str(out_png))
    assert img is not None and img.shape[1] >= 1400
