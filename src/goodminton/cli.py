"""Typer CLI entrypoint for Goodminton."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Literal, Optional

import cv2
import typer
import uvicorn

from goodminton.analytics.playtime import recompute_playtime_for_analysis
from goodminton.calibration.auto_detect import auto_detect_court
from goodminton.calibration.geometry import draw_court_overlay
from goodminton.colab_runner import run_colab_batch
from goodminton.core.config import PipelineConfig
from goodminton.core.types import MatchAnalysis
from goodminton.pipeline import run_analysis
from goodminton.physics.shuttle_3d import reconstruct_shuttle_3d_track
from goodminton.shuttle.postprocess import clean_shuttle_track
from goodminton.video.reader import extract_clip, extract_median_frame, probe_video
from goodminton.viz.heatmap import render_player_heatmap
from goodminton.viz.highlights import export_highlight_video, highlight_filename
from goodminton.viz.renderer import export_playtime_video, render_annotated_video
from goodminton.web.app import create_calibration_app

app = typer.Typer(help="Goodminton — AI badminton match video analyzer.")

_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi"}


def _resolve_video_inputs(inputs: list[Path]) -> list[Path]:
    """Expand file/directory inputs into an ordered list of video paths."""
    resolved: list[Path] = []
    for item in inputs:
        if not item.exists():
            raise typer.BadParameter(f"Video path not found: {item}")
        if item.is_dir():
            for child in sorted(item.iterdir()):
                if not child.is_file():
                    continue
                if child.name.startswith(".") or child.name.startswith("._"):
                    continue
                if child.suffix.lower() not in _VIDEO_EXTS:
                    continue
                if (
                    child.stem.endswith("_annotated")
                    or child.stem.endswith("_playtime")
                    or child.stem.endswith("_highlight")
                ):
                    continue
                resolved.append(child)
        else:
            resolved.append(item)

    if not resolved:
        raise typer.BadParameter("No video files found in the provided input path(s).")
    return resolved


@app.command()
def clip(
    video: Path = typer.Argument(..., help="Input video path."),
    start: float = typer.Option(0.0, "--start", "-s", help="Start time in seconds."),
    duration: float = typer.Option(60.0, "--duration", "-d", help="Duration in seconds."),
    output: Path = typer.Option(Path("outputs/clip.mp4"), "--output", "-o", help="Output clip path."),
) -> None:
    """Extract a test clip preserving rotation and audio."""
    out = extract_clip(video, output, start_s=start, duration_s=duration)
    typer.echo(f"Saved clip to {out}")


@app.command("calibrate-auto")
def calibrate_auto(
    video: Path = typer.Argument(..., help="Input video path."),
    output: Path = typer.Option(Path("outputs/calibration.json"), "--output", "-o", help="Calibration JSON path."),
    debug_img: Optional[Path] = typer.Option(None, "--debug-img", help="Optional debug overlay JPEG path."),
) -> None:
    """Automatically detect BWF court lines and solve camera calibration."""
    meta = probe_video(video)
    median_bg = extract_median_frame(video, num_samples=15, metadata=meta)
    _, cal, diag = auto_detect_court(median_bg)
    if cal is None:
        typer.echo(f"Auto-calibration failed: {diag}", err=True)
        if debug_img is not None:
            debug_img.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(debug_img), median_bg)
        raise typer.Exit(code=1)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(cal.model_dump_json(indent=2), encoding="utf-8")
    typer.echo(
        f"Saved calibration to {output} ({len(cal.keypoints_2d)} keypoints, RMS={cal.reprojection_error_px:.2f} px)"
    )

    if debug_img is not None:
        debug_img.parent.mkdir(parents=True, exist_ok=True)
        overlay = draw_court_overlay(median_bg, cal)
        cv2.imwrite(str(debug_img), overlay)
        typer.echo(f"Saved debug overlay to {debug_img}")


@app.command("calibrate-ui")
def calibrate_ui(
    video: Path = typer.Argument(..., help="Input video path."),
    output: Path = typer.Option(Path("outputs/calibration.json"), "--output", "-o", help="Calibration JSON path."),
    host: str = typer.Option("127.0.0.1", help="Bind host."),
    port: int = typer.Option(8000, help="Bind port."),
) -> None:
    """Launch the local FastAPI web UI for court calibration."""
    web_app = create_calibration_app(video, output)
    typer.echo(f"Opening Goodminton Calibration UI at http://{host}:{port}")
    uvicorn.run(web_app, host=host, port=port)


@app.command()
def analyze(
    videos: list[Path] = typer.Argument(
        ...,
        help="One or more input video paths, or a directory containing videos.",
    ),
    calibration: Optional[Path] = typer.Option(
        None,
        "--calibration",
        "-c",
        help="Existing calibration.json path (or directory of <stem>.json calibrations for multi-video).",
    ),
    output_dir: Path = typer.Option(Path("outputs"), "--output-dir", "-o", help="Directory for outputs."),
    start: float = typer.Option(0.0, "--start", help="Optional start offset (s)."),
    duration: Optional[float] = typer.Option(None, "--duration", help="Optional duration (s)."),
    render_video: bool = typer.Option(False, "--render-video", help="Render annotated.mp4."),
    shuttle_backend: Literal["tracknetv3", "motion", "none"] = typer.Option("tracknetv3", "--shuttle-backend"),
    sample_fps: Optional[float] = typer.Option(
        25.0,
        "--sample-fps",
        min=0.0,
        help="Target analysis frame rate cap (default: 25 fps; keeps native fps if source is lower; pass 0 for native source fps).",
    ),
    preprocess: Literal["native_16x9", "two_band", "letterbox"] = typer.Option("native_16x9", "--preprocess"),
    encoder: Literal["auto", "videotoolbox", "nvenc", "libx264"] = typer.Option("auto", "--encoder"),
    court_alpha: float = typer.Option(
        0.18,
        "--court-alpha",
        min=0.0,
        max=1.0,
        help="Opacity of court and net overlay lines (0.0 hides them, 1.0 is opaque).",
    ),
    device: Literal["auto", "mps", "cuda", "cpu"] = typer.Option("auto", "--device"),
    batch_size: int = typer.Option(
        16,
        "--batch-size",
        min=8,
        help="Frame batch size for YOLO inference (16 for M2/T4, 32 for L4/A100).",
    ),
    near1: Optional[str] = typer.Option(None, "--near1", help="Optional display name for Near-1 player."),
    near2: Optional[str] = typer.Option(None, "--near2", help="Optional display name for Near-2 player."),
    far1: Optional[str] = typer.Option(None, "--far1", help="Optional display name for Far-1 player."),
    far2: Optional[str] = typer.Option(None, "--far2", help="Optional display name for Far-2 player."),
    enable_scoring: bool = typer.Option(
        False,
        "--enable-scoring/--disable-scoring",
        help="Enable rally segmentation and score HUD (disabled by default).",
    ),
    heatmap: bool = typer.Option(
        True,
        "--heatmap/--no-heatmap",
        help="Generate court movement heatmap.png.",
    ),
    pose: bool = typer.Option(
        True,
        "--pose/--no-pose",
        help="Run pose model for hip/wrist keypoints (recommended for occluded player depth).",
    ),
    minimap_shuttle: bool = typer.Option(
        False,
        "--minimap-shuttle/--no-minimap-shuttle",
        help="Draw experimental 3D shuttlecock position on the 2D minimap.",
    ),
    playtime: bool = typer.Option(
        True,
        "--playtime/--no-playtime",
        help="Segment active playtime vs idle breaks (independent of --enable-scoring).",
    ),
    playtime_heatmap: bool = typer.Option(
        True,
        "--playtime-heatmap/--full-heatmap",
        help="Filter heatmap and movement stats to active playtime only.",
    ),
    export_playtime: bool = typer.Option(
        False,
        "--export-playtime",
        help="Also export a trimmed MP4 (<stem>_playtime.mp4) with idle time removed.",
    ),
    match_type: Literal["auto", "singles", "doubles"] = typer.Option(
        "auto",
        "--match-type",
        help="Match format: auto-detect 1v1 vs 2v2, or force singles/doubles.",
    ),
    highlights: Optional[bool] = typer.Option(
        None,
        "--highlights/--no-highlights",
        help="Generate non-idle highlight videos in highlights/ (default: enabled automatically when processing multiple videos).",
    ),
    highlights_dir: Optional[Path] = typer.Option(
        None,
        "--highlights-dir",
        help="Optional custom output directory for highlight videos (default: <output_dir>/highlights).",
    ),
    game_label: Optional[str] = typer.Option(
        None,
        "--game-label",
        help="Optional game label badge for single-video highlight export (multi-video auto-labels Game 1, Game 2, ...).",
    ),
    highlight_score: bool = typer.Option(
        False,
        "--highlight-score/--no-highlight-score",
        help="Show score HUD on highlight videos (disabled by default).",
    ),
    highlight_minimap: bool = typer.Option(
        False,
        "--highlight-minimap/--no-highlight-minimap",
        help="Show 2D minimap on highlight videos (disabled by default).",
    ),
    highlight_overlays: bool = typer.Option(
        False,
        "--highlight-overlays/--no-highlight-overlays",
        help="Show court lines, player boxes, shuttle trail, and playtime HUD on highlight videos (disabled by default).",
    ),
    highlight_pad_s: float = typer.Option(
        0.0,
        "--highlight-pad-s",
        min=0.0,
        max=3.0,
        help="Optional padding (s) before/after each active segment in highlight videos.",
    ),
) -> None:
    """Run full badminton analysis (players, shuttle speed, and optional rallies/scoring/highlights)."""
    video_list = _resolve_video_inputs(videos)
    is_multi = len(video_list) > 1
    eff_highlights = is_multi if highlights is None else bool(highlights)
    eff_scoring = bool(enable_scoring or (eff_highlights and highlight_score))

    player_names = {
        slot: val.strip()
        for slot, val in (("Near-1", near1), ("Near-2", near2), ("Far-1", far1), ("Far-2", far2))
        if val is not None and val.strip()
    }
    eff_sample_fps = None if (sample_fps is not None and sample_fps <= 0) else sample_fps
    cfg = PipelineConfig(
        device=device,
        player_batch_size=batch_size,
        sample_fps=eff_sample_fps,
        shuttle_backend=shuttle_backend,
        tracknet_preprocess=preprocess,
        video_encoder=encoder,
        court_overlay_alpha=court_alpha,
        generate_heatmap=heatmap,
        enable_pose=pose,
        show_minimap_shuttle=minimap_shuttle,
        enable_scoring=eff_scoring,
        enable_playtime=playtime,
        playtime_heatmap_only=playtime_heatmap,
        match_type=match_type,
        player_names=player_names,
    )

    if not is_multi:
        video = video_list[0]
        cal_for_video = (
            (calibration / f"{video.stem}.json")
            if (calibration is not None and calibration.is_dir())
            else calibration
        )
        if calibration is not None and calibration.is_dir() and cal_for_video is not None and not cal_for_video.is_file():
            cal_for_video = None

        analysis = run_analysis(
            video_path=video,
            calibration_path=cal_for_video,
            output_dir=output_dir,
            config=cfg,
            start_s=start,
            duration_s=duration,
            render_video=render_video,
        )
        if export_playtime and analysis.playtime_segments:
            pt_mp4 = output_dir / f"{video.stem}_playtime.mp4"
            export_playtime_video(
                video,
                pt_mp4,
                analysis.playtime_segments,
                video_encoder=encoder,
            )
            typer.echo(f"Saved play-only video -> {pt_mp4}")

        if eff_highlights:
            if analysis.playtime_segments:
                hl_dir = highlights_dir or (output_dir / "highlights")
                hl_mp4 = hl_dir / highlight_filename(video.stem)
                export_highlight_video(
                    video,
                    hl_mp4,
                    analysis,
                    game_label=game_label,
                    show_score_hud=highlight_score,
                    show_minimap=highlight_minimap,
                    show_overlays=highlight_overlays,
                    show_minimap_shuttle=minimap_shuttle,
                    player_names=player_names,
                    court_overlay_alpha=court_alpha,
                    pad_s=highlight_pad_s,
                    match_source_quality=True,
                    video_encoder=encoder,
                )
                typer.echo(f"Saved highlight video -> {hl_mp4}")
            else:
                typer.echo(
                    f"Warning: no active playtime segments detected for {video.name}; skipping highlight.",
                    err=True,
                )

        pt_msg = (
            f"playtime={analysis.total_playtime_s:.1f}s ({100.0 * analysis.playtime_ratio:.1f}%), "
            f"playtime_rallies={len(analysis.playtime_segments)}"
            if analysis.playtime_segments
            else "playtime=none"
        )
        if eff_scoring:
            typer.echo(
                f"Analysis complete: rallies={analysis.rally_count}, "
                f"score=Near {analysis.final_score_near}-{analysis.final_score_far} Far, "
                f"peak_speed={analysis.peak_shuttle_speed_kmh} km/h, {pt_msg}, "
                f"outputs={output_dir}"
            )
        else:
            typer.echo(
                f"Analysis complete: frames={len(analysis.frame_players)}, "
                f"{pt_msg}, players={cfg.player_names}, outputs={output_dir}"
            )
        return

    # Multi-video batch mode: write per-game analytics into analytics/ and highlights into highlights/
    analytics_dir = output_dir / "analytics"
    analytics_dir.mkdir(parents=True, exist_ok=True)
    hl_dir = highlights_dir or (output_dir / "highlights")
    if eff_highlights:
        hl_dir.mkdir(parents=True, exist_ok=True)

    artifact_map = {
        "annotated.mp4": "{stem}_annotated.mp4",
        "heatmap.png": "{stem}_heatmap.png",
        "match_analysis.json": "{stem}_match_analysis.json",
        "playtime.csv": "{stem}_playtime.csv",
        "rallies.csv": "{stem}_rallies.csv",
        "shots.csv": "{stem}_shots.csv",
        "calibration.json": "{stem}_calibration.json",
    }

    exported_highlights: list[Path] = []
    for game_idx, vpath in enumerate(video_list, start=1):
        typer.echo(f"\n=== [Game {game_idx}/{len(video_list)}] {vpath.name} ===")
        cal_for_video: Optional[Path] = None
        if calibration is not None:
            if calibration.is_dir():
                cand = calibration / f"{vpath.stem}.json"
                cal_for_video = cand if cand.is_file() else None
            else:
                cal_for_video = calibration

        staging_dir = analytics_dir / f".tmp_{game_idx}_{vpath.stem}"
        staging_dir.mkdir(parents=True, exist_ok=True)
        try:
            analysis = run_analysis(
                video_path=vpath,
                calibration_path=cal_for_video,
                output_dir=staging_dir,
                config=cfg,
                start_s=start,
                duration_s=duration,
                render_video=render_video,
            )
            for src_name, dst_tmpl in artifact_map.items():
                sp = staging_dir / src_name
                if sp.is_file():
                    shutil.copy2(sp, analytics_dir / dst_tmpl.format(stem=vpath.stem))

            if export_playtime and analysis.playtime_segments:
                pt_mp4 = analytics_dir / f"{vpath.stem}_playtime.mp4"
                export_playtime_video(
                    vpath,
                    pt_mp4,
                    analysis.playtime_segments,
                    video_encoder=encoder,
                )
                typer.echo(f"Saved play-only video -> {pt_mp4}")

            if eff_highlights:
                if analysis.playtime_segments:
                    hl_mp4 = hl_dir / highlight_filename(vpath.stem, game_number=game_idx)
                    export_highlight_video(
                        vpath,
                        hl_mp4,
                        analysis,
                        game_label=f"Game {game_idx}",
                        show_score_hud=highlight_score,
                        show_minimap=highlight_minimap,
                        show_overlays=highlight_overlays,
                        show_minimap_shuttle=minimap_shuttle,
                        player_names=player_names,
                        court_overlay_alpha=court_alpha,
                        pad_s=highlight_pad_s,
                        match_source_quality=True,
                        video_encoder=encoder,
                    )
                    exported_highlights.append(hl_mp4)
                    typer.echo(f"Saved Game {game_idx} highlight -> {hl_mp4}")
                else:
                    typer.echo(
                        f"Warning: no active playtime segments detected for {vpath.name}; skipping Game {game_idx} highlight.",
                        err=True,
                    )
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)

    hl_summary = f", highlights={hl_dir} ({len(exported_highlights)} file(s))" if eff_highlights else ""
    typer.echo(f"\nBatch complete: {len(video_list)} games -> analytics={analytics_dir}{hl_summary}")


@app.command("render")
def render_cmd(
    video: Path = typer.Argument(..., help="Input video path."),
    analysis_json: Path = typer.Argument(..., help="Existing match_analysis.json path."),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Output MP4 path (default: <json_dir>/annotated.mp4).",
    ),
    start: float = typer.Option(0.0, "--start", help="Optional start offset (s)."),
    duration: Optional[float] = typer.Option(None, "--duration", help="Optional duration (s)."),
    encoder: Literal["auto", "videotoolbox", "nvenc", "libx264"] = typer.Option("auto", "--encoder"),
    court_alpha: float = typer.Option(
        0.18,
        "--court-alpha",
        min=0.0,
        max=1.0,
        help="Opacity of court and net overlay lines (0.0 hides them, 1.0 is opaque).",
    ),
    near1: Optional[str] = typer.Option(None, "--near1", help="Override Near-1 display name."),
    near2: Optional[str] = typer.Option(None, "--near2", help="Override Near-2 display name."),
    far1: Optional[str] = typer.Option(None, "--far1", help="Override Far-1 display name."),
    far2: Optional[str] = typer.Option(None, "--far2", help="Override Far-2 display name."),
    show_score_hud: bool = typer.Option(
        False,
        "--show-score-hud/--hide-score-hud",
        help="Show top score HUD banner during rendering.",
    ),
    heatmap: bool = typer.Option(
        True,
        "--heatmap/--no-heatmap",
        help="Also regenerate heatmap.png alongside annotated.mp4.",
    ),
    reclean_shuttle: bool = typer.Option(
        False,
        "--reclean-shuttle",
        help="Re-run upgraded shuttle false-positive filtering using saved player boxes before rendering.",
    ),
    update_json: bool = typer.Option(
        True,
        "--update-json/--no-update-json",
        help="Save updated player_names (or recleaned shuttle track) back to match_analysis.json.",
    ),
    minimap_shuttle: bool = typer.Option(
        False,
        "--minimap-shuttle/--no-minimap-shuttle",
        help="Draw experimental 3D shuttlecock position on the 2D minimap.",
    ),
    show_playtime_hud: bool = typer.Option(
        True,
        "--show-playtime-hud/--hide-playtime-hud",
        help="Draw live IN PLAY / IDLE badge and playtime clock.",
    ),
    playtime_heatmap: bool = typer.Option(
        True,
        "--playtime-heatmap/--full-heatmap",
        help="Filter regenerated heatmap to active playtime only.",
    ),
    recompute_playtime: bool = typer.Option(
        False,
        "--recompute-playtime",
        help="Recompute active playtime segments from saved tracks + source audio before rendering.",
    ),
) -> None:
    """Re-render annotated.mp4 (and heatmap.png) from an existing match_analysis.json without re-tracking."""
    analysis = MatchAnalysis.model_validate_json(analysis_json.read_text(encoding="utf-8"))
    names = dict(analysis.player_names)
    for key, val in (("Near-1", near1), ("Near-2", near2), ("Far-1", far1), ("Far-2", far2)):
        if val is not None:
            names[key] = val

    changed = False
    if reclean_shuttle:
        before_vis = sum(1 for p in analysis.shuttle_track if p.visible)
        cleaned = clean_shuttle_track(
            analysis.shuttle_track,
            frame_players=analysis.frame_players,
            audio_hits=analysis.audio_hits,
        )
        analysis.shuttle_track = reconstruct_shuttle_3d_track(
            cleaned,
            analysis.frame_players,
            analysis.calibration,
        )
        after_vis = sum(1 for p in analysis.shuttle_track if p.visible)
        n_interp = sum(1 for p in analysis.shuttle_track if p.visible and p.interpolated)
        with_3d = sum(1 for p in analysis.shuttle_track if p.visible and p.court_xy is not None)
        delta_vis = after_vis - before_vis
        typer.echo(
            f"Recleaned shuttle track: {before_vis} -> {after_vis} visible frames "
            f"(net {delta_vis:+d}, interpolated {n_interp}, 3D minimap coverage {with_3d}/{after_vis})"
        )
        changed = True

    if recompute_playtime:
        recompute_playtime_for_analysis(analysis, video_path=video)
        typer.echo(
            f"Playtime: {len(analysis.playtime_segments)} rallies, "
            f"{analysis.total_playtime_s:.1f}s ({100.0 * analysis.playtime_ratio:.1f}%) "
            f"[{analysis.playtime_method}]"
        )
        changed = True

    if names != analysis.player_names:
        analysis.player_names = names
        changed = True

    if update_json and changed:
        analysis_json.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")

    out_mp4 = output or (analysis_json.parent / "annotated.mp4")
    if heatmap:
        h_out = out_mp4.parent / "heatmap.png"
        render_player_heatmap(
            analysis,
            h_out,
            player_names=names,
            video_path=video,
            playtime_only=playtime_heatmap,
        )
        typer.echo(f"Saved heatmap -> {h_out}")

    out_path = render_annotated_video(
        video,
        out_mp4,
        analysis,
        start_s=start,
        duration_s=duration,
        video_encoder=encoder,
        show_score_hud=show_score_hud,
        player_names=names,
        court_overlay_alpha=court_alpha,
        show_minimap_shuttle=minimap_shuttle,
        show_playtime_hud=show_playtime_hud,
        verbose=True,
    )
    typer.echo(f"Saved annotated video -> {out_path}")


@app.command("heatmap")
def heatmap_cmd(
    analysis_json: Path = typer.Argument(..., help="Existing match_analysis.json path."),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Output PNG path (default: <json_dir>/heatmap.png).",
    ),
    video: Optional[Path] = typer.Option(
        None,
        "--video",
        "-v",
        help="Optional source video path for player crop thumbnails (defaults to video path saved in JSON).",
    ),
    sigma_m: float = typer.Option(
        0.42,
        "--sigma-m",
        min=0.1,
        max=2.0,
        help="Gaussian KDE smoothing radius in meters.",
    ),
    split: bool = typer.Option(
        False,
        "--split",
        help="Also export individual PNGs for all + each player.",
    ),
    no_names: bool = typer.Option(
        False,
        "--no-names",
        help="Hide saved player names unless explicitly passed via --near1/--near2/--far1/--far2.",
    ),
    near1: Optional[str] = typer.Option(None, "--near1", help="Override Near-1 display name."),
    near2: Optional[str] = typer.Option(None, "--near2", help="Override Near-2 display name."),
    far1: Optional[str] = typer.Option(None, "--far1", help="Override Far-1 display name."),
    far2: Optional[str] = typer.Option(None, "--far2", help="Override Far-2 display name."),
    playtime_only: bool = typer.Option(
        True,
        "--playtime-only/--all-frames",
        help="Compute heatmap and player movement stats only over active playtime segments.",
    ),
    recompute_playtime: bool = typer.Option(
        False,
        "--recompute-playtime",
        help="Recompute active playtime segments from saved tracks + source audio first.",
    ),
    update_json: bool = typer.Option(
        True,
        "--update-json/--no-update-json",
        help="Persist recomputed playtime segments back to match_analysis.json.",
    ),
) -> None:
    """Render a BWF court movement heatmap from an existing match_analysis.json."""
    analysis = MatchAnalysis.model_validate_json(analysis_json.read_text(encoding="utf-8"))
    if recompute_playtime:
        recompute_playtime_for_analysis(analysis, video_path=video)
        typer.echo(
            f"Playtime: {len(analysis.playtime_segments)} rallies, "
            f"{analysis.total_playtime_s:.1f}s ({100.0 * analysis.playtime_ratio:.1f}%) "
            f"[{analysis.playtime_method}]"
        )
        if update_json:
            analysis_json.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")

    out_path = output or (analysis_json.parent / "heatmap.png")
    names = {} if no_names else dict(analysis.player_names)
    for key, val in (("Near-1", near1), ("Near-2", near2), ("Far-1", far1), ("Far-2", far2)):
        if val is not None and val.strip():
            names[key] = val.strip()

    outputs = render_player_heatmap(
        analysis,
        out_path,
        player_names=names,
        sigma_m=sigma_m,
        split_players=split,
        video_path=video,
        playtime_only=playtime_only,
    )
    for tag, p in outputs.items():
        typer.echo(f"Saved {tag} heatmap -> {p}")


@app.command("trim-idle")
def trim_idle_cmd(
    video: Path = typer.Argument(..., help="Input video path."),
    analysis_json: Path = typer.Argument(..., help="Existing match_analysis.json path."),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Output play-only MP4 path (default: <json_dir>/<video_stem>_playtime.mp4).",
    ),
    recompute_playtime: bool = typer.Option(
        False,
        "--recompute-playtime",
        help="Recompute active playtime segments even if already present in JSON.",
    ),
    pad_s: float = typer.Option(
        0.0,
        "--pad-s",
        min=0.0,
        max=3.0,
        help="Optional padding (s) before/after each active segment.",
    ),
    encoder: Literal["auto", "videotoolbox", "nvenc", "libx264"] = typer.Option("auto", "--encoder"),
    update_json: bool = typer.Option(
        True,
        "--update-json/--no-update-json",
        help="Persist newly computed playtime segments back to match_analysis.json.",
    ),
) -> None:
    """Export a play-only MP4 with idle breaks between rallies removed."""
    analysis = MatchAnalysis.model_validate_json(analysis_json.read_text(encoding="utf-8"))
    if recompute_playtime or not analysis.playtime_segments:
        recompute_playtime_for_analysis(analysis, video_path=video)
        if update_json:
            analysis_json.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")

    if not analysis.playtime_segments:
        typer.echo("No active playtime segments detected; nothing to export.", err=True)
        if allow_empty:
            return
        raise typer.Exit(code=1)

    out_mp4 = output or (analysis_json.parent / f"{video.stem}_playtime.mp4")
    out_path = export_playtime_video(
        video,
        out_mp4,
        analysis.playtime_segments,
        video_encoder=encoder,
        pad_s=pad_s,
        verbose=True,
    )
    orig_s = analysis.video.duration_s or (analysis.total_playtime_s + analysis.total_idle_s)
    saved_pct = (100.0 * max(0.0, orig_s - analysis.total_playtime_s) / orig_s) if orig_s > 0 else 0.0
    typer.echo(
        f"Exported {len(analysis.playtime_segments)} active segments: "
        f"{analysis.total_playtime_s:.1f}s / {orig_s:.1f}s "
        f"(saved {saved_pct:.1f}% idle time) -> {out_path}"
    )


@app.command("highlight")
def highlight_cmd(
    video: Path = typer.Argument(..., help="Input video path."),
    analysis_json: Path = typer.Argument(..., help="Existing match_analysis.json path."),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Output highlight MP4 path (default: <json_dir>/<video_stem>_highlight.mp4).",
    ),
    game_label: Optional[str] = typer.Option(
        None,
        "--game-label",
        help="Optional game label badge shown on top-left (e.g. 'Game 1').",
    ),
    show_score_hud: bool = typer.Option(
        False,
        "--show-score-hud/--hide-score-hud",
        help="Show top score HUD banner during highlight rendering (disabled by default).",
    ),
    show_minimap: bool = typer.Option(
        False,
        "--show-minimap/--hide-minimap",
        help="Show 2D court minimap during highlight rendering (disabled by default).",
    ),
    show_overlays: bool = typer.Option(
        False,
        "--show-overlays/--hide-overlays",
        help="Show court wireframe, player boxes, shuttle trail, and playtime HUD (disabled by default).",
    ),
    minimap_shuttle: bool = typer.Option(
        False,
        "--minimap-shuttle/--no-minimap-shuttle",
        help="Draw experimental 3D shuttlecock position on the 2D minimap (when --show-minimap is enabled).",
    ),
    court_alpha: float = typer.Option(
        0.18,
        "--court-alpha",
        min=0.0,
        max=1.0,
        help="Opacity of court and net overlay lines (when --show-overlays is enabled).",
    ),
    pad_s: float = typer.Option(
        0.0,
        "--pad-s",
        min=0.0,
        max=3.0,
        help="Optional padding (s) before/after each active segment.",
    ),
    match_source_quality: bool = typer.Option(
        True,
        "--match-source-quality/--standard-quality",
        help="Match source video/audio bitrate and quality (default: enabled).",
    ),
    encoder: Literal["auto", "videotoolbox", "nvenc", "libx264"] = typer.Option("auto", "--encoder"),
    recompute_playtime: bool = typer.Option(
        False,
        "--recompute-playtime",
        help="Recompute active playtime segments even if already present in JSON.",
    ),
    update_json: bool = typer.Option(
        True,
        "--update-json/--no-update-json",
        help="Persist recomputed playtime segments or player names back to match_analysis.json.",
    ),
    allow_empty: bool = typer.Option(
        False,
        "--allow-empty",
        help="Exit 0 with a warning instead of failing if no active playtime segments are found.",
    ),
    near1: Optional[str] = typer.Option(None, "--near1", help="Override Near-1 display name."),
    near2: Optional[str] = typer.Option(None, "--near2", help="Override Near-2 display name."),
    far1: Optional[str] = typer.Option(None, "--far1", help="Override Far-1 display name."),
    far2: Optional[str] = typer.Option(None, "--far2", help="Override Far-2 display name."),
) -> None:
    """Export a source-quality non-idle highlight MP4 with optional Game label and annotations."""
    analysis = MatchAnalysis.model_validate_json(analysis_json.read_text(encoding="utf-8"))
    names = dict(analysis.player_names)
    for key, val in (("Near-1", near1), ("Near-2", near2), ("Far-1", far1), ("Far-2", far2)):
        if val is not None:
            names[key] = val

    changed = False
    if recompute_playtime or not analysis.playtime_segments:
        recompute_playtime_for_analysis(analysis, video_path=video)
        changed = True
    if names != analysis.player_names:
        analysis.player_names = names
        changed = True
    if update_json and changed:
        analysis_json.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")

    if not analysis.playtime_segments:
        typer.echo("No active playtime segments detected; nothing to export.", err=True)
        if allow_empty:
            return
        raise typer.Exit(code=1)

    out_mp4 = output or (analysis_json.parent / highlight_filename(video.stem))
    out_path = export_highlight_video(
        video,
        out_mp4,
        analysis,
        game_label=game_label,
        show_score_hud=show_score_hud,
        show_minimap=show_minimap,
        show_overlays=show_overlays,
        show_minimap_shuttle=minimap_shuttle,
        player_names=names,
        court_overlay_alpha=court_alpha,
        pad_s=pad_s,
        match_source_quality=match_source_quality,
        video_encoder=encoder,
        verbose=True,
    )
    typer.echo(f"Saved highlight video -> {out_path}")


@app.command("eval")
def evaluate(
    prediction: Path = typer.Argument(..., help="match_analysis.json path."),
    ground_truth: Path = typer.Argument(..., help="Ground-truth JSON path with `rallies` list."),
) -> None:
    """Evaluate predicted rally counts, timestamps, and points against ground truth."""
    pred = MatchAnalysis.model_validate_json(prediction.read_text(encoding="utf-8"))
    gt = json.loads(ground_truth.read_text(encoding="utf-8"))
    gt_rallies = gt.get("rallies", [])

    matched = 0
    winner_correct = 0
    for gr in gt_rallies:
        gs, ge = float(gr["start_s"]), float(gr["end_s"])
        best_r = min(
            pred.rallies,
            key=lambda r: abs(r.start_s - gs) + abs(r.end_s - ge),
            default=None,
        )
        if best_r and abs(best_r.start_s - gs) <= 1.5 and abs(best_r.end_s - ge) <= 1.5:
            matched += 1
            if "winner_side" in gr:
                pt = next((p for p in pred.points if p.rally_idx == best_r.rally_idx), None)
                if pt and pt.winner_side == gr["winner_side"]:
                    winner_correct += 1

    typer.echo(
        f"Predicted rallies: {pred.rally_count} vs GT: {len(gt_rallies)} | "
        f"Timestamp matches (±1.5s): {matched}/{len(gt_rallies)} | "
        f"Winner matches: {winner_correct}/{len(gt_rallies)}"
    )


@app.command("colab-batch")
def colab_batch_cmd(
    drive_folder: Optional[str] = typer.Argument(
        None,
        help="Google Drive folder URL, folder ID, or path inside Drive (e.g. 'Badminton Matches 2026').",
    ),
    gpu: Optional[Literal["L4", "T4", "G4", "A100", "H100", "CPU"]] = typer.Option(
        None,
        "--gpu",
        help="Colab VM accelerator shape (prompted after listing VMs if omitted).",
    ),
    high_mem: bool = typer.Option(
        False,
        "--high-mem",
        help="Request high-RAM VM shape (supported on T4, A100, CPU; ignored on L4).",
    ),
    auth: Literal["adc", "oauth2"] = typer.Option(
        "oauth2",
        "--auth",
        help="google-colab-cli auth strategy (oauth2 includes Drive/Colab scopes).",
    ),
    session: Optional[str] = typer.Option(
        None,
        "--session",
        "-s",
        help="Optional custom Colab CLI session name.",
    ),
    batch_size: Optional[int] = typer.Option(
        None,
        "--batch-size",
        min=8,
        help="Override YOLO inference batch size (defaults to 32 on L4/A100/G4/H100, 16 on T4).",
    ),
    render_video: bool = typer.Option(
        True,
        "--render-video/--no-render-video",
        help="Render annotated MP4 videos alongside heatmaps.",
    ),
    pose: bool = typer.Option(
        True,
        "--pose/--no-pose",
        help="Enable YOLO pose keypoints during analysis.",
    ),
    sample_fps: Optional[float] = typer.Option(
        25.0,
        "--sample-fps",
        min=0.0,
        help="Target analysis frame rate cap (default: 25 fps; keeps native fps if source is lower; pass 0 for native source fps).",
    ),
    court_alpha: float = typer.Option(
        0.18,
        "--court-alpha",
        min=0.0,
        max=1.0,
        help="Opacity of court and net overlay lines.",
    ),
    export_playtime: bool = typer.Option(
        False,
        "--export-playtime",
        help="Also export idle-trimmed <stem>_playtime.mp4 for each set.",
    ),
    match_type: Literal["auto", "singles", "doubles"] = typer.Option(
        "auto",
        "--match-type",
        help="Match format: auto-detect 1v1 vs 2v2, or force singles/doubles.",
    ),
    highlights: Optional[bool] = typer.Option(
        None,
        "--highlights/--no-highlights",
        help="Generate non-idle game highlight MP4s in <drive_folder>/highlights/ (default: auto-enabled when multiple videos are present).",
    ),
    highlights_only: bool = typer.Option(
        False,
        "--highlights-only",
        help="Only generate highlight videos from existing analytics/<stem>_match_analysis.json without running tracking.",
    ),
    render_only: bool = typer.Option(
        False,
        "--render-only",
        help="Only re-render <stem>_annotated.mp4 from existing analytics/<stem>_match_analysis.json without running tracking.",
    ),
    highlight_score: bool = typer.Option(
        False,
        "--highlight-score/--no-highlight-score",
        help="Show score HUD on highlight videos (disabled by default).",
    ),
    highlight_minimap: bool = typer.Option(
        False,
        "--highlight-minimap/--no-highlight-minimap",
        help="Show 2D minimap on highlight videos (disabled by default).",
    ),
    highlight_overlays: bool = typer.Option(
        False,
        "--highlight-overlays/--no-highlight-overlays",
        help="Show court lines, player boxes, shuttle trail, and playtime HUD on highlight videos (disabled by default).",
    ),
    highlight_pad_s: float = typer.Option(
        0.0,
        "--highlight-pad-s",
        min=0.0,
        max=3.0,
        help="Optional padding (s) before/after each active segment in highlight videos.",
    ),
    calibrations_dir: Optional[Path] = typer.Option(
        Path("outputs/calibrations"),
        "--calibrations-dir",
        help="Local folder with matching <stem>.json calibrations to reuse on Colab.",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Re-analyze videos that already have outputs in <drive_folder>/analytics/.",
    ),
    keep_vm: bool = typer.Option(
        False,
        "--keep-vm",
        help="Keep the Colab VM running after finishing instead of stopping it automatically.",
    ),
    reuse_session: bool = typer.Option(
        False,
        "--reuse-session",
        help="Reuse an already-running Colab --session (skips VM provisioning and Drive mount if already mounted).",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Skip confirmation prompts (defaults to L4 if --gpu omitted).",
    ),
    list_vms: bool = typer.Option(
        False,
        "--list-vms",
        help="Only list available Colab VM shapes and live CU balance, then exit.",
    ),
) -> None:
    """Provision a Colab GPU VM, mount Google Drive, estimate CU cost, and batch-analyze videos into analytics/."""
    eff_sample_fps = None if (sample_fps is not None and sample_fps <= 0) else sample_fps
    run_colab_batch(
        drive_folder=drive_folder,
        gpu=gpu,
        high_mem=high_mem,
        auth=auth,
        session=session,
        batch_size=batch_size,
        render_video=render_video,
        enable_pose=pose,
        sample_fps=eff_sample_fps,
        court_alpha=court_alpha,
        export_playtime=export_playtime,
        match_type=match_type,
        highlights=highlights,
        highlights_only=highlights_only,
        render_only=render_only,
        highlight_score=highlight_score,
        highlight_minimap=highlight_minimap,
        highlight_overlays=highlight_overlays,
        highlight_pad_s=highlight_pad_s,
        calibrations_dir=calibrations_dir,
        overwrite=overwrite,
        keep_vm=keep_vm,
        reuse_session=reuse_session,
        assume_yes=yes,
        list_vms_only=list_vms,
    )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
