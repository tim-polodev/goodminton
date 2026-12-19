"""Non-idle game highlight video exporter with Game N label badge and source-quality matching."""

from __future__ import annotations

import subprocess
import tempfile
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from goodminton.analytics.playtime import cumulative_playtime_at
from goodminton.calibration.court_model import COURT_LINES_3D, NET_LINES_3D
from goodminton.calibration.geometry import _sample_line_polyline, draw_court_overlay
from goodminton.core.types import MatchAnalysis, PlaytimeSegment, ShotMetrics
from goodminton.video.reader import VideoReader, probe_video
from goodminton.viz.renderer import (
    _adaptive_max_dt,
    _display_name,
    _draw_dashed_rect,
    _draw_minimap,
    _draw_playtime_badge,
    _draw_score_hud,
    _export_segments_and_concat,
    _fmt_duration,
    _nearest_by_ts,
    _select_audio_bitrate,
    _select_video_encoder_args,
    _slot_color,
)

_BADGE_BG_BGR = (15, 22, 28)
_BADGE_ACCENT_BGR = (70, 230, 120)
_BADGE_BORDER_BGR = (96, 114, 130)
_BADGE_TEXT_BGR = (245, 250, 255)


@dataclass(frozen=True)
class _BadgeGeometry:
    x0: int
    y0: int
    badge_w: int
    badge_h: int
    accent_w: int
    font_scale: float
    thickness: int
    text_x: int
    text_y: int


def highlight_filename(stem: str, game_number: int | None = None) -> str:
    """Return canonical highlight filename (`game_<N>_<stem>_highlight.mp4` or `<stem>_highlight.mp4`)."""
    if game_number is not None:
        return f"game_{int(game_number)}_{stem}_highlight.mp4"
    return f"{stem}_highlight.mp4"


def merge_playtime_intervals(
    segments: list[PlaytimeSegment],
    duration_max: float,
    pad_s: float = 0.0,
) -> list[tuple[float, float]]:
    """Clamp, pad, sort, and merge overlapping active playtime intervals."""
    intervals: list[tuple[float, float]] = []
    pad = max(0.0, float(pad_s))
    for seg in sorted(segments, key=lambda s: s.start_s):
        a = max(0.0, float(seg.start_s) - pad)
        b = min(float(duration_max), float(seg.end_s) + pad)
        if b - a <= 1e-3:
            continue
        if intervals and a <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], b))
        else:
            intervals.append((a, b))
    return intervals


def _compute_game_badge_geometry(
    width: int,
    height: int,
    game_label: str,
    top_y: int | None = None,
) -> _BadgeGeometry:
    min_dim = max(160, min(int(width), int(height)))
    scale = max(0.35, min_dim / 1080.0)
    margin_x = max(8, int(round(20 * scale)))
    y0 = int(top_y) if top_y is not None else max(8, int(round(24 * scale)))
    font_scale = max(0.45, round(0.90 * scale, 2))
    thickness = max(1, int(round(2.0 * scale)))
    (tw, th), _ = cv2.getTextSize(game_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    accent_w = max(3, int(round(6 * scale)))
    pad_x = max(8, int(round(16 * scale)))
    pad_y = max(6, int(round(12 * scale)))
    badge_w = min(max(1, width - margin_x - 4), accent_w + 2 * pad_x + tw)
    badge_h = min(max(1, height - y0 - 4), th + 2 * pad_y)
    text_x = accent_w + pad_x
    text_y = (badge_h + th) // 2
    return _BadgeGeometry(
        x0=margin_x,
        y0=y0,
        badge_w=badge_w,
        badge_h=badge_h,
        accent_w=accent_w,
        font_scale=font_scale,
        thickness=thickness,
        text_x=text_x,
        text_y=text_y,
    )


def draw_game_label_badge(
    frame: np.ndarray,
    game_label: str,
    top_y: int | None = None,
) -> tuple[int, int, int, int]:
    """Draw a semi-transparent top-left `Game N` pill badge onto `frame` and return `(x0, y0, x1, y1)`."""
    h, w = frame.shape[:2]
    g = _compute_game_badge_geometry(w, h, game_label, top_y=top_y)
    x0, y0 = g.x0, g.y0
    x1, y1 = x0 + g.badge_w, y0 + g.badge_h
    if x0 < 0 or y0 < 0 or x1 >= w or y1 >= h:
        return x0, y0, x1, y1

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), _BADGE_BG_BGR, -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x1, y1), _BADGE_BORDER_BGR, 1, cv2.LINE_AA)
    cv2.rectangle(frame, (x0, y0), (x0 + g.accent_w, y1), _BADGE_ACCENT_BGR, -1)
    cv2.putText(
        frame,
        game_label,
        (x0 + g.text_x, y0 + g.text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        g.font_scale,
        _BADGE_TEXT_BGR,
        g.thickness,
        cv2.LINE_AA,
    )
    return x0, y0, x1, y1


def render_game_badge_png(
    width: int,
    height: int,
    game_label: str,
    output_png: Path,
    top_y: int | None = None,
) -> tuple[int, int, int, int]:
    """Render a compact 4-channel BGRA `Game N` badge PNG for ffmpeg overlay and return `(x0, y0, w, h)`."""
    g = _compute_game_badge_geometry(width, height, game_label, top_y=top_y)
    bw, bh = max(2, g.badge_w), max(2, g.badge_h)
    bgra = np.zeros((bh, bw, 4), dtype=np.uint8)
    bgra[:, :, 0] = _BADGE_BG_BGR[0]
    bgra[:, :, 1] = _BADGE_BG_BGR[1]
    bgra[:, :, 2] = _BADGE_BG_BGR[2]
    bgra[:, :, 3] = 200  # ~0.78 opacity

    # Subtle 1px outer border, then left emerald accent bar
    cv2.rectangle(bgra, (0, 0), (bw - 1, bh - 1), (*_BADGE_BORDER_BGR, 225), 1, cv2.LINE_AA)
    ax_end = min(bw, g.accent_w)
    bgra[:, :ax_end, 0:3] = _BADGE_ACCENT_BGR
    bgra[:, :ax_end, 3] = 255

    # Anti-aliased text blended via separate alpha mask to prevent dark halos
    text_mask = np.zeros((bh, bw), dtype=np.uint8)
    cv2.putText(
        text_mask,
        game_label,
        (g.text_x, g.text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        g.font_scale,
        255,
        g.thickness,
        cv2.LINE_AA,
    )
    t_alpha = text_mask.astype(np.float32) / 255.0
    for c in range(3):
        bg_c = bgra[:, :, c].astype(np.float32)
        bgra[:, :, c] = np.clip(
            bg_c * (1.0 - t_alpha) + float(_BADGE_TEXT_BGR[c]) * t_alpha,
            0.0,
            255.0,
        ).astype(np.uint8)
    bgra[:, :, 3] = np.maximum(bgra[:, :, 3], text_mask)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_png), bgra):
        raise RuntimeError(f"Failed to write game badge PNG: {output_png}")
    return g.x0, g.y0, bw, bh


def _export_clean_highlight(
    vpath: Path,
    out_path: Path,
    intervals: list[tuple[float, float]],
    has_audio: bool,
    game_label: str | None,
    width: int,
    height: int,
    enc_args: list[str],
    audio_bitrate: str,
    verbose: bool = True,
) -> None:
    """Fast O(1)-RAM per-segment encode + lossless concat for clean highlight clips."""
    with tempfile.TemporaryDirectory() as tmpdir:
        overlay_png: Path | None = None
        overlay_xy: tuple[int, int] | None = None
        if game_label:
            overlay_png = Path(tmpdir) / "game_badge.png"
            bx, by, _, _ = render_game_badge_png(width, height, game_label, overlay_png)
            overlay_xy = (bx, by)

        _export_segments_and_concat(
            vpath=vpath,
            out_path=out_path,
            intervals=intervals,
            has_audio=has_audio,
            enc_args=enc_args,
            audio_bitrate=audio_bitrate,
            log_prefix="[Highlight]",
            overlay_png=overlay_png,
            overlay_xy=overlay_xy,
            verbose=verbose,
        )


def _export_annotated_highlight(
    vpath: Path,
    out_path: Path,
    analysis: MatchAnalysis,
    intervals: list[tuple[float, float]],
    meta_width: int,
    meta_height: int,
    meta_fps: float,
    meta_has_audio: bool,
    meta,
    game_label: str | None,
    show_score_hud: bool,
    show_minimap: bool,
    show_overlays: bool,
    show_minimap_shuttle: bool,
    player_names: dict[str, str] | None,
    court_overlay_alpha: float,
    enc_args: list[str],
    audio_bitrate: str,
    verbose: bool,
) -> None:
    """Frame-rendered highlight path when score HUD, minimap, or court/player overlays are enabled."""
    names = player_names if player_names is not None else analysis.player_names
    fp_sorted = sorted(analysis.frame_players, key=lambda fp: fp.timestamp_s)
    fp_ts = np.array([fp.timestamp_s for fp in fp_sorted], dtype=np.float64)
    fp_max_dt = _adaptive_max_dt(fp_ts)
    sh_sorted = sorted(analysis.shuttle_track, key=lambda sp: sp.timestamp_s)
    sh_ts = np.array([sp.timestamp_s for sp in sh_sorted], dtype=np.float64)
    sh_max_dt = _adaptive_max_dt(sh_ts)
    sh_diffs = np.diff(sh_ts) if sh_ts.size >= 2 else np.empty(0, dtype=np.float64)
    sh_pos = sh_diffs[sh_diffs > 0]
    sh_median_dt = float(np.median(sh_pos)) if sh_pos.size > 0 else (1.0 / max(1.0, meta_fps))
    shuttle_gap_s = max(0.12, 2.5 * sh_median_dt)
    points_by_rally = {p.rally_idx: p for p in analysis.points}
    all_shots: list[ShotMetrics] = [s for r in analysis.rallies for s in r.shots]

    court_polys = None
    net_polys = None
    if show_overlays and analysis.calibration is not None:
        court_polys = [
            _sample_line_polyline(analysis.calibration, p0, p1, steps=24).astype(np.int32)
            for p0, p1 in COURT_LINES_3D
        ]
        net_polys = [
            _sample_line_polyline(analysis.calibration, p0, p1, steps=16).astype(np.int32)
            for p0, p1 in NET_LINES_3D
        ]

    total_out_s = sum(b - a for a, b in intervals)
    est_frames = max(1, int(round(total_out_s * meta_fps)))

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{meta_width}x{meta_height}",
        "-r",
        f"{meta_fps:.6f}",
        "-i",
        "-",
    ]
    if meta_has_audio:
        a_lines: list[str] = []
        a_concat: list[str] = []
        for idx, (a, b) in enumerate(intervals):
            a_lines.append(f"[1:a:0]atrim=start={a:.4f}:end={b:.4f},asetpts=PTS-STARTPTS[a{idx}];")
            a_concat.append(f"[a{idx}]")
        a_lines.append(f"{''.join(a_concat)}concat=n={len(intervals)}:v=0:a=1[outa]")
        cmd.extend(
            [
                "-i",
                str(vpath),
                "-filter_complex",
                "\n".join(a_lines),
                "-map",
                "0:v:0",
                "-map",
                "[outa]",
                "-c:a",
                "aac",
                "-b:a",
                audio_bitrate,
                "-shortest",
            ]
        )
    else:
        cmd.extend(["-map", "0:v:0"])
    cmd.extend(enc_args)
    cmd.extend(["-movflags", "+faststart", str(out_path)])

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    render_t0 = time.perf_counter()
    last_log = render_t0
    rendered_frames = 0
    try:
        for a, b in intervals:
            trail: deque[tuple[int, int]] = deque(maxlen=12)
            last_shuttle_ts = -1e9
            last_shuttle_an_fidx = -999
            last_shuttle_px: tuple[int, int] | None = None
            mm_trail: deque[tuple[float, float, float | None]] = deque(maxlen=12)
            last_mm_ts = -1e9
            last_mm_an_fidx = -999
            last_mm_xy: tuple[float, float] | None = None

            with VideoReader(vpath, start_s=a, duration_s=(b - a), metadata=meta) as reader:
                for _, ts, frame in reader:
                    canvas = frame
                    fp = _nearest_by_ts(fp_ts, fp_sorted, ts, max_diff_s=fp_max_dt) if (show_overlays or show_minimap) else None
                    players = fp.players if fp is not None else []
                    sp = (
                        _nearest_by_ts(sh_ts, sh_sorted, ts, max_diff_s=sh_max_dt)
                        if (show_overlays or (show_minimap and show_minimap_shuttle))
                        else None
                    )

                    if show_overlays:
                        canvas = draw_court_overlay(
                            canvas,
                            analysis.calibration,
                            draw_labels=False,
                            alpha=court_overlay_alpha,
                            line_thickness=1,
                            court_polys=court_polys,
                            net_polys=net_polys,
                        )
                        if players:
                            box_layer = canvas.copy()
                            for p in players:
                                x1, y1, x2, y2 = [int(round(v)) for v in p.bbox_xyxy]
                                color = _slot_color(p)
                                if p.is_occluded:
                                    _draw_dashed_rect(box_layer, (x1, y1), (x2, y2), color, thickness=1, dash=8)
                                else:
                                    cv2.rectangle(box_layer, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
                            cv2.addWeighted(box_layer, 0.32, canvas, 0.68, 0, canvas)

                        for p in players:
                            x1, y1, _, _ = [int(round(v)) for v in p.bbox_xyxy]
                            color = _slot_color(p)
                            name = _display_name(p.slot_label, names)
                            label = f"{name} (hold)" if p.is_occluded else f"{name} {p.speed_mps:.1f}m/s"
                            pos = (x1, max(20, y1 - 6))
                            cv2.putText(canvas, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.48, (12, 16, 20), 2, cv2.LINE_AA)
                            cv2.putText(canvas, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)

                        if sp is not None and sp.visible and sp.x is not None and sp.y is not None:
                            pt_px = (int(round(sp.x)), int(round(sp.y)))
                            if (ts - last_shuttle_ts) > shuttle_gap_s or (
                                last_shuttle_px is not None
                                and np.hypot(pt_px[0] - last_shuttle_px[0], pt_px[1] - last_shuttle_px[1]) > 150.0
                            ):
                                trail.clear()
                            if not trail or sp.frame_idx != last_shuttle_an_fidx:
                                trail.append(pt_px)
                                last_shuttle_an_fidx = sp.frame_idx
                            last_shuttle_ts = ts
                            last_shuttle_px = pt_px
                            for ti in range(1, len(trail)):
                                alpha = ti / len(trail)
                                cv2.line(canvas, trail[ti - 1], trail[ti], (0, int(255 * alpha), 255), 2, cv2.LINE_AA)
                            cv2.circle(canvas, pt_px, 7, (0, 255, 255), 2, cv2.LINE_AA)
                        elif (ts - last_shuttle_ts) > shuttle_gap_s:
                            trail.clear()

                    if show_minimap and show_minimap_shuttle:
                        if sp is not None and sp.visible and sp.court_xy is not None:
                            cx, cy = float(sp.court_xy[0]), float(sp.court_xy[1])
                            if (ts - last_mm_ts) > shuttle_gap_s or (
                                last_mm_xy is not None
                                and float(np.hypot(cx - last_mm_xy[0], cy - last_mm_xy[1])) > 3.5
                            ):
                                mm_trail.clear()
                            if not mm_trail or sp.frame_idx != last_mm_an_fidx:
                                mm_trail.append((cx, cy, sp.height_m))
                                last_mm_an_fidx = sp.frame_idx
                            last_mm_ts = ts
                            last_mm_xy = (cx, cy)
                        elif (ts - last_mm_ts) > shuttle_gap_s:
                            mm_trail.clear()

                    active_shot: ShotMetrics | None = None
                    if show_score_hud:
                        active_shot = _draw_score_hud(canvas, analysis, ts, all_shots, points_by_rally)

                    badge_bottom_y: int | None = None
                    if game_label:
                        _, _, _, b_y1 = draw_game_label_badge(
                            canvas,
                            game_label,
                            top_y=96 if show_score_hud else None,
                        )
                        badge_bottom_y = b_y1

                    if show_overlays and analysis.playtime_segments:
                        segs = analysis.playtime_segments
                        total_play = (
                            analysis.total_playtime_s
                            if analysis.total_playtime_s > 0
                            else sum(s.duration_s for s in segs)
                        )
                        is_active = False
                        seg_num = 0
                        for s_i, seg in enumerate(segs):
                            if seg.start_s <= ts <= seg.end_s:
                                is_active = True
                                seg_num = s_i + 1
                                break
                            if ts > seg.end_s:
                                seg_num = s_i + 1
                        cum_play = cumulative_playtime_at(ts, segs)
                        play_top_y = (badge_bottom_y + 10) if badge_bottom_y is not None else (96 if show_score_hud else 24)
                        _draw_playtime_badge(
                            canvas,
                            is_active=is_active,
                            cum_play_s=cum_play,
                            total_play_s=total_play,
                            seg_num=seg_num,
                            total_segs=len(segs),
                            top_y=play_top_y,
                        )

                    if show_minimap:
                        _draw_minimap(
                            canvas,
                            players,
                            active_shot,
                            player_names=names,
                            top_y=96 if show_score_hud else 24,
                            shuttle_trail=(
                                list(mm_trail) if (show_minimap_shuttle and mm_trail) else None
                            ),
                        )

                    proc.stdin.write(canvas.tobytes())
                    rendered_frames += 1
                    now = time.perf_counter()
                    if verbose and (now - last_log) >= 5.0:
                        elapsed = max(1e-3, now - render_t0)
                        enc_fps = rendered_frames / elapsed
                        pct = min(100.0, 100.0 * rendered_frames / est_frames)
                        eta = max(0.0, (est_frames - rendered_frames) / max(1e-3, enc_fps))
                        print(
                            f"  [Highlight] {rendered_frames}/{est_frames} frames ({pct:.1f}%) | "
                            f"{enc_fps:.1f} fps | elapsed {_fmt_duration(elapsed)} | ETA {_fmt_duration(eta)}",
                            flush=True,
                        )
                        last_log = now
    finally:
        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(
                f"ffmpeg highlight rendering failed (exit {rc}): {stderr_bytes.decode(errors='ignore')}"
            )


def export_highlight_video(
    video_path: str | Path,
    output_mp4: str | Path,
    analysis: MatchAnalysis,
    game_label: str | None = None,
    show_score_hud: bool = False,
    show_minimap: bool = False,
    show_overlays: bool = False,
    show_minimap_shuttle: bool = False,
    player_names: dict[str, str] | None = None,
    court_overlay_alpha: float = 0.18,
    pad_s: float = 0.0,
    match_source_quality: bool = True,
    video_encoder: str = "auto",
    verbose: bool = True,
) -> Path:
    """Export a non-idle game highlight MP4 matching source quality, with optional Game N badge and HUDs."""
    if not analysis.playtime_segments:
        raise ValueError("Cannot export highlight video: no active playtime segments found.")

    vpath = Path(video_path)
    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = probe_video(vpath)
    fps = meta.fps if meta.fps > 0 else 30.0
    dur_max = meta.duration_s if meta.duration_s > 0 else max(s.end_s for s in analysis.playtime_segments) + pad_s

    intervals = merge_playtime_intervals(analysis.playtime_segments, duration_max=dur_max, pad_s=pad_s)
    if not intervals:
        raise ValueError("No non-empty active playtime intervals remain after clamping.")

    enc_args = _select_video_encoder_args(
        video_encoder,
        match_source_quality=match_source_quality,
        source_meta=meta,
    )
    audio_br = _select_audio_bitrate(source_meta=meta, match_source_quality=match_source_quality)
    enc_name = enc_args[1] if len(enc_args) > 1 else video_encoder
    total_out_s = sum(b - a for a, b in intervals)
    use_annotated = bool(show_score_hud or show_minimap or show_overlays)

    if verbose:
        mode = "annotated" if use_annotated else "clean"
        lbl = f" [{game_label}]" if game_label else ""
        print(
            f"[Highlight{lbl}] Exporting {len(intervals)} non-idle segments ({_fmt_duration(total_out_s)}, "
            f"{mode}, encoder={enc_name}, quality={'source' if match_source_quality else 'standard'}) -> {out_path}",
            flush=True,
        )

    if not use_annotated:
        _export_clean_highlight(
            vpath=vpath,
            out_path=out_path,
            intervals=intervals,
            has_audio=meta.has_audio,
            game_label=game_label,
            width=meta.width,
            height=meta.height,
            enc_args=enc_args,
            audio_bitrate=audio_br,
            verbose=verbose,
        )
    else:
        _export_annotated_highlight(
            vpath=vpath,
            out_path=out_path,
            analysis=analysis,
            intervals=intervals,
            meta_width=meta.width,
            meta_height=meta.height,
            meta_fps=fps,
            meta_has_audio=meta.has_audio,
            meta=meta,
            game_label=game_label,
            show_score_hud=show_score_hud,
            show_minimap=show_minimap,
            show_overlays=show_overlays,
            show_minimap_shuttle=show_minimap_shuttle,
            player_names=player_names,
            court_overlay_alpha=court_overlay_alpha,
            enc_args=enc_args,
            audio_bitrate=audio_br,
            verbose=verbose,
        )

    return out_path
