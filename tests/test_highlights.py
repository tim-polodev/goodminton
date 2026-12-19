"""Tests for source-quality non-idle highlight generation, Game N badge, and multi-video CLI."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from goodminton import cli as cli_mod
from goodminton.core.types import (
    MatchAnalysis,
    PlaytimeSegment,
    PointEvent,
    RallySegment,
    VideoMetadata,
)
from goodminton.video.reader import probe_video, read_frame_at
from goodminton.viz import renderer as renderer_mod
from goodminton.viz.highlights import (
    draw_game_label_badge,
    export_highlight_video,
    highlight_filename,
    render_game_badge_png,
)
from tests.test_calibration import make_synthetic_rear_camera_cal
from tests.test_playtime import _make_synthetic_frames


def _make_synthetic_mp4(
    out_path: Path,
    duration_s: float = 6.0,
    width: int = 640,
    height: int = 360,
    fps: int = 15,
    color: str = "blue",
    with_audio: bool = True,
) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s={width}x{height}:r={fps}:d={duration_s}",
    ]
    if with_audio:
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=440:sample_rate=48000:duration={duration_s}",
            ]
        )
    cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
    if with_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "128k"])
    cmd.append(str(out_path))
    subprocess.run(cmd, check=True)
    return out_path


def test_probe_video_extracts_codec_and_bitrate_and_compat(tmp_path: Path) -> None:
    mp4 = _make_synthetic_mp4(tmp_path / "src.mp4", duration_s=3.0, width=640, height=360, fps=15)
    meta = probe_video(mp4)
    assert meta.video_codec == "h264"
    assert meta.pix_fmt == "yuv420p"
    assert meta.video_bit_rate is not None and meta.video_bit_rate > 0
    assert meta.audio_bit_rate is not None and meta.audio_bit_rate > 0

    # Backwards compatibility: old JSON without codec/bitrate fields still validates cleanly
    legacy_payload = {
        "path": str(mp4),
        "width": 640,
        "height": 360,
        "coded_width": 640,
        "coded_height": 360,
        "fps": 15.0,
        "duration_s": 3.0,
        "nb_frames": 45,
        "has_audio": True,
    }
    legacy_meta = VideoMetadata.model_validate(legacy_payload)
    assert legacy_meta.video_bit_rate is None
    assert legacy_meta.video_codec is None


def test_encoder_and_audio_source_quality_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    src_h264 = VideoMetadata(
        path="a.mp4",
        width=1920,
        height=1080,
        coded_width=1920,
        coded_height=1080,
        fps=50.0,
        duration_s=10.0,
        nb_frames=500,
        video_bit_rate=20_000_000,
        audio_bit_rate=317_375,
        video_codec="h264",
    )
    src_hevc = src_h264.model_copy(update={"video_codec": "hevc"})

    # 1. VideoToolbox path
    monkeypatch.setattr(
        renderer_mod.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout=" h264_videotoolbox\n", stderr=""),
    )
    vt_std = renderer_mod._select_video_encoder_args("auto", match_source_quality=False, source_meta=src_h264)
    assert vt_std[1] == "h264_videotoolbox"
    assert "8M" in vt_std

    vt_h264 = renderer_mod._select_video_encoder_args("auto", match_source_quality=True, source_meta=src_h264)
    assert vt_h264[vt_h264.index("-b:v") + 1] == "20000000"

    vt_hevc = renderer_mod._select_video_encoder_args("auto", match_source_quality=True, source_meta=src_hevc)
    assert vt_hevc[vt_hevc.index("-b:v") + 1] == "23000000"

    vt_unknown = renderer_mod._select_video_encoder_args("auto", match_source_quality=True, source_meta=None)
    assert vt_unknown[vt_unknown.index("-b:v") + 1] == "25M"

    # 2. NVENC path
    monkeypatch.setattr(
        renderer_mod.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout=" h264_nvenc\n", stderr=""),
    )
    monkeypatch.setattr(renderer_mod, "_nvenc_is_usable", lambda: True)
    nv_std = renderer_mod._select_video_encoder_args("auto", match_source_quality=False)
    nv_hq = renderer_mod._select_video_encoder_args("auto", match_source_quality=True)
    assert nv_std[nv_std.index("-cq") + 1] == "20"
    assert nv_hq[nv_hq.index("-cq") + 1] == "15"

    # 3. libx264 fallback
    x264_std = renderer_mod._select_video_encoder_args("libx264", match_source_quality=False)
    x264_hq = renderer_mod._select_video_encoder_args("libx264", match_source_quality=True)
    assert x264_std[x264_std.index("-crf") + 1] == "20"
    assert x264_hq[x264_hq.index("-crf") + 1] == "16"

    # 4. Audio bitrate helper
    assert renderer_mod._select_audio_bitrate(src_h264, match_source_quality=False) == "192k"
    assert renderer_mod._select_audio_bitrate(src_h264, match_source_quality=True) == "317k"
    assert renderer_mod._select_audio_bitrate(
        src_h264.model_copy(update={"audio_bit_rate": 64_000}), match_source_quality=True
    ) == "128k"
    assert renderer_mod._select_audio_bitrate(None, match_source_quality=True) == "256k"


def test_game_badge_rendering_resolutions(tmp_path: Path) -> None:
    assert highlight_filename("match", game_number=2) == "game_2_match_highlight.mp4"
    assert highlight_filename("match") == "match_highlight.mp4"

    for idx, (w, h) in enumerate(((1920, 1080), (1080, 1920), (320, 240)), start=1):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        x0, y0, x1, y1 = draw_game_label_badge(frame, f"Game {idx}")
        assert 0 <= x0 < x1 < w
        assert 0 <= y0 < y1 < h
        assert int(np.max(frame[y0:y1, x0:x1])) > 200

        png_path = tmp_path / f"badge_{w}x{h}.png"
        bx, by, bw, bh = render_game_badge_png(w, h, f"Game {idx}", png_path)
        assert png_path.is_file()
        assert (bx, by) == (x0, y0)
        bgra = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
        assert bgra is not None and bgra.shape == (bh, bw, 4)
        assert int(np.max(bgra[:, :, 3])) == 255
        # Emerald left accent bar (BGR: 70, 230, 120)
        assert int(bgra[bh // 2, 1, 1]) >= 220


def test_export_highlight_video_clean_and_annotated_with_fps_mismatch(tmp_path: Path) -> None:
    src_mp4 = _make_synthetic_mp4(tmp_path / "game_src.mp4", duration_s=6.0, width=1280, height=720, fps=15)
    meta = probe_video(src_mp4)
    cal = make_synthetic_rear_camera_cal()
    # Intentionally generate 5 fps analysis tracks while source video is 15 fps
    frames_5fps = _make_synthetic_frames(6.0, 5.0, [(0.5, 2.0), (3.5, 5.0)])
    segs = [
        PlaytimeSegment(segment_idx=0, start_s=0.5, end_s=2.0, duration_s=1.5, start_frame=2, end_frame=10),
        PlaytimeSegment(segment_idx=1, start_s=3.5, end_s=5.0, duration_s=1.5, start_frame=17, end_frame=25),
    ]
    analysis = MatchAnalysis(
        video=meta,
        calibration=cal,
        rally_count=1,
        final_score_near=1,
        final_score_far=0,
        rallies=[
            RallySegment(
                rally_idx=0,
                start_frame=2,
                end_frame=10,
                start_s=0.5,
                end_s=2.0,
                duration_s=1.5,
                shot_count=2,
            )
        ],
        points=[
            PointEvent(
                rally_idx=0,
                winner_side="near",
                near_score=1,
                far_score=0,
            )
        ],
        frame_players=frames_5fps,
        playtime_segments=segs,
        total_playtime_s=3.0,
        total_idle_s=3.0,
        playtime_ratio=0.5,
    )

    # 1. Default clean highlight: only non-idle play + Game 1 badge, NO score HUD / minimap
    clean_mp4 = tmp_path / "clean_hl.mp4"
    export_highlight_video(
        src_mp4,
        clean_mp4,
        analysis,
        game_label="Game 1",
        video_encoder="libx264",
        verbose=False,
    )
    clean_meta = probe_video(clean_mp4)
    assert clean_meta.has_audio
    assert clean_meta.width == 1280 and clean_meta.height == 720
    assert 2.6 <= clean_meta.duration_s <= 3.4

    clean_frame = read_frame_at(clean_mp4, 1.0, metadata=clean_meta)
    # Pure blue in BGR has high B (~255) and low G (~0) and low R (~0)
    top_left_patch = clean_frame[5:80, 5:220]
    assert int(np.max(top_left_patch[:, :, 2])) > 100  # Bright text/badge in top-left
    # Top-right minimap area and top-center score area must stay clean blue (no HUD/minimap)
    top_right_patch = clean_frame[96:350, 1020:1265]
    top_center_patch = clean_frame[18:70, 350:800]
    assert float(np.mean(top_right_patch[:, :, 2])) < 20.0
    assert float(np.mean(top_center_patch[:, :, 2])) < 20.0

    # 2. Annotated highlight: enable score HUD, minimap, and overlays
    ann_mp4 = tmp_path / "ann_hl.mp4"
    export_highlight_video(
        src_mp4,
        ann_mp4,
        analysis,
        game_label="Game 2",
        show_score_hud=True,
        show_minimap=True,
        show_overlays=True,
        video_encoder="libx264",
        verbose=False,
    )
    ann_meta = probe_video(ann_mp4)
    assert ann_meta.has_audio
    assert 2.6 <= ann_meta.duration_s <= 3.4
    ann_frame = read_frame_at(ann_mp4, 1.0, metadata=ann_meta)
    # Score HUD (top-center), minimap (top-right), and Game 2 badge (below score HUD) must be rendered
    assert float(np.max(ann_frame[18:70, 350:800, 1])) > 80.0
    assert float(np.max(ann_frame[96:350, 1020:1265, 1])) > 80.0
    assert float(np.max(ann_frame[92:180, 5:220, 2])) > 100.0


def test_highlight_cli_command(tmp_path: Path) -> None:
    src_mp4 = _make_synthetic_mp4(tmp_path / "match.mp4", duration_s=5.0, width=640, height=360, fps=10)
    meta = probe_video(src_mp4)
    cal = make_synthetic_rear_camera_cal()
    analysis = MatchAnalysis(
        video=meta,
        calibration=cal,
        rally_count=0,
        final_score_near=0,
        final_score_far=0,
        frame_players=_make_synthetic_frames(5.0, 10.0, [(0.5, 2.0), (3.0, 4.5)]),
        playtime_segments=[
            PlaytimeSegment(segment_idx=0, start_s=0.5, end_s=2.0, duration_s=1.5, start_frame=5, end_frame=20),
            PlaytimeSegment(segment_idx=1, start_s=3.0, end_s=4.5, duration_s=1.5, start_frame=30, end_frame=45),
        ],
        total_playtime_s=3.0,
        total_idle_s=2.0,
        playtime_ratio=0.6,
    )
    json_path = tmp_path / "match_analysis.json"
    json_path.write_text(analysis.model_dump_json(), encoding="utf-8")

    runner = CliRunner()
    out_clean = tmp_path / "cli_clean.mp4"
    res = runner.invoke(
        cli_mod.app,
        [
            "highlight",
            str(src_mp4),
            str(json_path),
            "--game-label",
            "Game 1",
            "--encoder",
            "libx264",
            "-o",
            str(out_clean),
        ],
    )
    assert res.exit_code == 0, res.output
    assert out_clean.is_file()
    assert 2.6 <= probe_video(out_clean).duration_s <= 3.4

    out_ann = tmp_path / "cli_ann.mp4"
    res_ann = runner.invoke(
        cli_mod.app,
        [
            "highlight",
            str(src_mp4),
            str(json_path),
            "--game-label",
            "Game 1",
            "--show-minimap",
            "--show-score-hud",
            "--show-overlays",
            "--encoder",
            "libx264",
            "-o",
            str(out_ann),
        ],
    )
    assert res_ann.exit_code == 0, res_ann.output
    assert out_ann.is_file()

    # Empty playtime segments: fails by default, exits 0 with --allow-empty
    empty_json = tmp_path / "empty_analysis.json"
    empty_analysis = analysis.model_copy(update={"playtime_segments": [], "frame_players": []})
    empty_json.write_text(empty_analysis.model_dump_json(), encoding="utf-8")

    res_fail = runner.invoke(
        cli_mod.app,
        ["highlight", str(src_mp4), str(empty_json), "-o", str(tmp_path / "none.mp4")],
    )
    assert res_fail.exit_code == 1

    res_ok = runner.invoke(
        cli_mod.app,
        ["highlight", str(src_mp4), str(empty_json), "--allow-empty", "-o", str(tmp_path / "none.mp4")],
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert not (tmp_path / "none.mp4").exists()


def test_multi_video_analyze_cli_creates_analytics_and_highlights(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    in_dir = tmp_path / "games"
    in_dir.mkdir()
    v1 = _make_synthetic_mp4(in_dir / "game_a.mp4", duration_s=5.0, width=640, height=360, fps=10, with_audio=False)
    v2 = _make_synthetic_mp4(in_dir / "game_b.mp4", duration_s=5.0, width=640, height=360, fps=10, with_audio=False)
    cal = make_synthetic_rear_camera_cal()
    seen_calls: list[tuple[str, bool]] = []

    def fake_run_analysis(
        video_path,
        calibration_path=None,
        output_dir="outputs",
        config=None,
        start_s=0.0,
        duration_s=None,
        render_video=False,
        **kwargs,
    ) -> MatchAnalysis:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = probe_video(video_path)
        seen_calls.append((Path(video_path).name, bool(config.enable_scoring if config else False)))
        analysis = MatchAnalysis(
            video=meta,
            calibration=cal,
            rally_count=0,
            final_score_near=0,
            final_score_far=0,
            frame_players=_make_synthetic_frames(5.0, 10.0, [(0.5, 1.5), (3.0, 4.0)]),
            playtime_segments=[
                PlaytimeSegment(segment_idx=0, start_s=0.5, end_s=1.5, duration_s=1.0, start_frame=5, end_frame=15),
                PlaytimeSegment(segment_idx=1, start_s=3.0, end_s=4.0, duration_s=1.0, start_frame=30, end_frame=40),
            ],
            total_playtime_s=2.0,
            total_idle_s=3.0,
            playtime_ratio=0.4,
        )
        (out_dir / "match_analysis.json").write_text(analysis.model_dump_json(), encoding="utf-8")
        (out_dir / "heatmap.png").write_bytes(b"png")
        (out_dir / "playtime.csv").write_text("segment_idx,start_s,end_s,duration_s\n", encoding="utf-8")
        return analysis

    monkeypatch.setattr(cli_mod, "run_analysis", fake_run_analysis)
    runner = CliRunner()

    # 1. Multi-file invocation -> analytics/ + highlights/ with Game 1 & Game 2
    out_multi = tmp_path / "out_multi"
    res1 = runner.invoke(
        cli_mod.app,
        [
            "analyze",
            str(v1),
            str(v2),
            "--output-dir",
            str(out_multi),
            "--encoder",
            "libx264",
        ],
    )
    assert res1.exit_code == 0, res1.output
    assert (out_multi / "analytics" / "game_a_match_analysis.json").is_file()
    assert (out_multi / "analytics" / "game_b_heatmap.png").is_file()
    hl1 = out_multi / "highlights" / "game_1_game_a_highlight.mp4"
    hl2 = out_multi / "highlights" / "game_2_game_b_highlight.mp4"
    assert hl1.is_file() and hl2.is_file()
    assert 1.6 <= probe_video(hl1).duration_s <= 2.4
    assert 1.6 <= probe_video(hl2).duration_s <= 2.4
    assert seen_calls == [("game_a.mp4", False), ("game_b.mp4", False)]

    # 2. Directory input + --no-highlights -> skips highlights/
    out_dir_mode = tmp_path / "out_dir_no_hl"
    res2 = runner.invoke(
        cli_mod.app,
        [
            "analyze",
            str(in_dir),
            "--output-dir",
            str(out_dir_mode),
            "--no-highlights",
        ],
    )
    assert res2.exit_code == 0, res2.output
    assert (out_dir_mode / "analytics" / "game_a_match_analysis.json").is_file()
    assert not (out_dir_mode / "highlights").exists()

    # 3. Single video input -> flat layout, no highlights/ by default
    out_single = tmp_path / "out_single"
    res3 = runner.invoke(
        cli_mod.app,
        [
            "analyze",
            str(v1),
            "--output-dir",
            str(out_single),
        ],
    )
    assert res3.exit_code == 0, res3.output
    assert (out_single / "match_analysis.json").is_file()
    assert not (out_single / "analytics").exists()
    assert not (out_single / "highlights").exists()

    # 4. Multi-file with --highlight-score auto-enables scoring
    seen_calls.clear()
    out_scored = tmp_path / "out_scored"
    res4 = runner.invoke(
        cli_mod.app,
        [
            "analyze",
            str(v1),
            str(v2),
            "--output-dir",
            str(out_scored),
            "--highlight-score",
            "--encoder",
            "libx264",
        ],
    )
    assert res4.exit_code == 0, res4.output
    assert seen_calls == [("game_a.mp4", True), ("game_b.mp4", True)]
    assert (out_scored / "highlights" / "game_1_game_a_highlight.mp4").is_file()
