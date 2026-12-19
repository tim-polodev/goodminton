"""Annotated video renderer with court wireframe, player tracking, shuttle tail, and 2D mini-map."""

from __future__ import annotations

import subprocess
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import TypeVar

import cv2
import numpy as np

from goodminton.analytics.playtime import cumulative_playtime_at
from goodminton.calibration.court_model import (
    COURT_LENGTH_M,
    COURT_LINES_3D,
    COURT_WIDTH_M,
    NET_LINES_3D,
    NET_Y_M,
)
from goodminton.calibration.geometry import _sample_line_polyline, draw_court_overlay
from goodminton.core.types import MatchAnalysis, PlayerDetection, PlaytimeSegment, ShotMetrics, VideoMetadata
from goodminton.video.reader import VideoReader, probe_video

_T = TypeVar("_T")


_SLOT_COLORS: dict[str, tuple[int, int, int]] = {
    "Near-1": (255, 220, 40),
    "Near-2": (60, 240, 180),
    "Far-1": (50, 140, 255),
    "Far-2": (220, 90, 255),
}


def _slot_color(p: PlayerDetection) -> tuple[int, int, int]:
    if p.slot_label in _SLOT_COLORS:
        return _SLOT_COLORS[p.slot_label]
    return (255, 210, 40) if p.team == "near" else (80, 120, 255)


def _display_name(slot_label: str, player_names: dict[str, str] | None) -> str:
    if player_names:
        return player_names.get(slot_label, slot_label)
    return slot_label


def _draw_dashed_rect(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash: int = 10,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    for (sx, sy), (ex, ey) in (
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ):
        length = float(np.hypot(ex - sx, ey - sy))
        if length < 1:
            continue
        steps = max(1, int(length // (dash * 2)))
        for i in range(steps + 1):
            t0 = (i * 2 * dash) / length
            t1 = min(1.0, ((i * 2 + 1) * dash) / length)
            if t0 >= 1.0:
                break
            p_a = (int(round(sx + t0 * (ex - sx))), int(round(sy + t0 * (ey - sy))))
            p_b = (int(round(sx + t1 * (ex - sx))), int(round(sy + t1 * (ey - sy))))
            cv2.line(img, p_a, p_b, color, thickness, cv2.LINE_AA)


def _draw_minimap(
    frame: np.ndarray,
    players: list[PlayerDetection],
    active_shot: ShotMetrics | None,
    player_names: dict[str, str] | None = None,
    top_y: int = 24,
    shuttle_trail: list[tuple[float, float, float | None]] | None = None,
) -> None:
    h, w = frame.shape[:2]
    map_w = max(140, int(w * 0.19))
    map_h = int(map_w * (COURT_LENGTH_M / COURT_WIDTH_M))
    pad = 16
    x0 = w - map_w - pad
    y0 = top_y

    if x0 < 0 or y0 + map_h > h:
        return

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0 - 8, y0 - 8), (x0 + map_w + 8, y0 + map_h + 8), (15, 22, 28), -1)
    cv2.rectangle(overlay, (x0, y0), (x0 + map_w, y0 + map_h), (24, 110, 68), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    def to_px(cx: float, cy: float) -> tuple[int, int]:
        px = int(round(x0 + (cx / COURT_WIDTH_M) * map_w))
        py = int(round(y0 + map_h - (cy / COURT_LENGTH_M) * map_h))
        return px, py

    for p0, p1 in COURT_LINES_3D:
        cv2.line(frame, to_px(p0[0], p0[1]), to_px(p1[0], p1[1]), (220, 230, 225), 1, cv2.LINE_AA)
    # Net line
    cv2.line(frame, to_px(0.0, NET_Y_M), to_px(COURT_WIDTH_M, NET_Y_M), (56, 189, 248), 2, cv2.LINE_AA)

    placed_boxes: list[tuple[int, int, int, int]] = []
    dot_positions: list[tuple[int, int]] = []
    for p in players:
        raw_px, raw_py = to_px(p.court_xy[0], p.court_xy[1])
        px = int(np.clip(raw_px, x0 - 4, x0 + map_w + 4))
        py = int(np.clip(raw_py, y0 - 4, y0 + map_h + 4))
        color = _slot_color(p)
        if p.is_occluded:
            cv2.circle(frame, (px, py), 5, color, 2, cv2.LINE_AA)
        else:
            cv2.circle(frame, (px, py), 5, color, -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 5, (255, 255, 255), 1, cv2.LINE_AA)
        dot_positions.append((px, py))

    # Draw player names with collision avoidance inside the minimap bounds
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.42
    for p, (px, py) in zip(players, dot_positions):
        name = _display_name(p.slot_label, player_names)
        (tw, th), baseline = cv2.getTextSize(name, font, font_scale, 1)
        color = _slot_color(p)

        # Candidate anchor (baseline_x, baseline_y): below, above, right, left
        candidates = [
            (px - tw // 2, py + 7 + th),
            (px - tw // 2, py - 8),
            (px + 8, py + th // 2),
            (px - 8 - tw, py + th // 2),
        ]
        min_x = x0 + 2
        max_x = max(min_x, x0 + map_w - tw - 2)
        min_y = y0 + th + 2
        max_y = max(min_y, y0 + map_h - baseline - 2)

        chosen: tuple[int, int, tuple[int, int, int, int]] | None = None
        for cx_cand, cy_cand in candidates:
            tx = int(np.clip(cx_cand, min_x, max_x))
            ty = int(np.clip(cy_cand, min_y, max_y))
            box = (tx - 2, ty - th - 2, tx + tw + 2, ty + baseline + 2)
            overlaps = any(
                not (box[2] <= pb[0] or box[0] >= pb[2] or box[3] <= pb[1] or box[1] >= pb[3])
                for pb in placed_boxes
            )
            if not overlaps:
                chosen = (tx, ty, box)
                break
        if chosen is None:
            tx = int(np.clip(candidates[0][0], min_x, max_x))
            ty = int(np.clip(candidates[0][1], min_y, max_y))
            chosen = (tx, ty, (tx - 2, ty - th - 2, tx + tw + 2, ty + baseline + 2))

        tx, ty, box = chosen
        placed_boxes.append(box)
        cv2.putText(frame, name, (tx, ty), font, font_scale, (10, 15, 20), 2, cv2.LINE_AA)
        cv2.putText(frame, name, (tx, ty), font, font_scale, color, 1, cv2.LINE_AA)

    if active_shot and active_shot.start_pos_3d and active_shot.landing_xy:
        s_pt = to_px(active_shot.start_pos_3d[0], active_shot.start_pos_3d[1])
        e_pt = to_px(active_shot.landing_xy[0], active_shot.landing_xy[1])
        cv2.line(frame, s_pt, e_pt, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, e_pt, 4, (0, 255, 255), -1)

    if shuttle_trail:
        clip_pts: list[tuple[int, int]] = []
        for cx, cy, _ in shuttle_trail:
            raw_x, raw_y = to_px(cx, cy)
            px = int(np.clip(raw_x, x0 - 6, x0 + map_w + 6))
            py = int(np.clip(raw_y, y0 - 6, y0 + map_h + 6))
            clip_pts.append((px, py))

        for ti in range(1, len(clip_pts)):
            alpha = ti / len(clip_pts)
            cv2.line(
                frame,
                clip_pts[ti - 1],
                clip_pts[ti],
                (0, int(255 * alpha), 255),
                2,
                cv2.LINE_AA,
            )

        cur_px, cur_py = clip_pts[-1]
        cur_z = shuttle_trail[-1][2]
        halo_r = int(np.clip(4.0 + (cur_z if cur_z is not None else 1.5) * 1.3, 4.0, 11.0))
        cv2.circle(frame, (cur_px, cur_py), halo_r, (140, 245, 255), 1, cv2.LINE_AA)
        cv2.circle(frame, (cur_px, cur_py), 4, (15, 22, 28), -1, cv2.LINE_AA)
        cv2.circle(frame, (cur_px, cur_py), 3, (0, 255, 255), -1, cv2.LINE_AA)


def _fmt_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    mins, s = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m{s:02d}s"
    hrs, m = divmod(mins, 60)
    return f"{hrs}h{m:02d}m{s:02d}s"


def _fmt_clock(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    mins, s = divmod(sec, 60)
    if mins < 60:
        return f"{mins:02d}:{s:02d}"
    hrs, m = divmod(mins, 60)
    return f"{hrs}:{m:02d}:{s:02d}"


def _draw_playtime_badge(
    frame: np.ndarray,
    is_active: bool,
    cum_play_s: float,
    total_play_s: float,
    seg_num: int,
    total_segs: int,
    top_y: int = 24,
) -> None:
    """Draw a compact top-left IN PLAY / IDLE pill with live cumulative playtime."""
    h, w = frame.shape[:2]
    x0, y0 = 16, top_y
    pill_w = min(280, max(210, int(w * 0.25)))
    pill_h = 54
    if x0 + pill_w >= w or y0 + pill_h >= h:
        return

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + pill_w, y0 + pill_h), (15, 22, 28), -1)
    cv2.addWeighted(overlay, 0.74, frame, 0.26, 0, frame)
    border_col = (70, 230, 120) if is_active else (72, 88, 104)
    cv2.rectangle(frame, (x0, y0), (x0 + pill_w, y0 + pill_h), border_col, 1, cv2.LINE_AA)

    dot_col = (70, 230, 120) if is_active else (150, 168, 185)
    status_txt = "IN PLAY" if is_active else "IDLE"
    cv2.circle(frame, (x0 + 16, y0 + 19), 5, dot_col, -1, cv2.LINE_AA)
    cv2.putText(
        frame,
        status_txt,
        (x0 + 28, y0 + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        dot_col,
        2,
        cv2.LINE_AA,
    )
    clock_txt = f"Play {_fmt_clock(cum_play_s)} / {_fmt_clock(total_play_s)} (R{seg_num}/{total_segs})"
    cv2.putText(
        frame,
        clock_txt,
        (x0 + 12, y0 + 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (228, 238, 246),
        1,
        cv2.LINE_AA,
    )


def _draw_score_hud(
    frame: np.ndarray,
    analysis: MatchAnalysis,
    ts: float,
    all_shots: list[ShotMetrics],
    points_by_rally: dict[int, object],
) -> ShotMetrics | None:
    """Draw top score/rally HUD banner and return the active or latest shot."""
    h, w = frame.shape[:2]
    current_rally = None
    completed_rallies = 0
    near_sc, far_sc = 0, 0
    for r in analysis.rallies:
        if r.start_s <= ts <= r.end_s:
            current_rally = r
        if ts >= r.end_s:
            completed_rallies += 1
            pt = points_by_rally.get(r.rally_idx)
            if pt is not None:
                near_sc, far_sc = pt.near_score, pt.far_score  # type: ignore[attr-defined]

    active_shot: ShotMetrics | None = None
    for s in all_shots:
        if s.start_s <= ts <= s.end_s:
            active_shot = s
            break
        if s.end_s <= ts:
            active_shot = s

    hud = frame.copy()
    cv2.rectangle(hud, (12, 12), (w - 12, 80), (15, 22, 28), -1)
    cv2.addWeighted(hud, 0.75, frame, 0.25, 0, frame)

    rally_num = (current_rally.rally_idx + 1) if current_rally else completed_rallies
    spd_txt = (
        f"{active_shot.launch_speed_kmh:.0f} km/h"
        if active_shot and active_shot.launch_speed_kmh is not None
        else "—"
    )
    peak_txt = (
        f"{analysis.peak_shuttle_speed_kmh:.0f} km/h"
        if analysis.peak_shuttle_speed_kmh is not None
        else "—"
    )
    cv2.putText(
        frame,
        f"SCORE  Near {near_sc} - {far_sc} Far   |   Rallies: {rally_num}/{analysis.rally_count}",
        (28, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (240, 248, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Shot Speed: {spd_txt}   |   Peak: {peak_txt}",
        (28, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (56, 230, 170),
        2,
        cv2.LINE_AA,
    )
    return active_shot


def _nvenc_is_usable() -> bool:
    """Verify h264_nvenc actually initializes on the host GPU (not merely listed by ffmpeg)."""
    try:
        probe = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=64x64:d=0.04",
                "-frames:v",
                "1",
                "-c:v",
                "h264_nvenc",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return probe.returncode == 0
    except Exception:
        return False


def _select_video_encoder_args(
    preferred: str = "auto",
    match_source_quality: bool = False,
    source_meta: VideoMetadata | None = None,
) -> list[str]:
    """Select hardware H.264 encoder (VideoToolbox on macOS, NVENC on CUDA) or multi-threaded libx264."""
    if preferred in ("auto", "videotoolbox", "nvenc"):
        encoders = ""
        try:
            proc = subprocess.run(
                ["ffmpeg", "-v", "quiet", "-encoders"],
                capture_output=True,
                text=True,
                check=False,
            )
            encoders = proc.stdout or ""
        except Exception:
            encoders = ""

        if "h264_videotoolbox" in encoders and preferred in ("auto", "videotoolbox"):
            if match_source_quality:
                if source_meta is not None and source_meta.video_bit_rate and source_meta.video_bit_rate > 0:
                    codec = (source_meta.video_codec or "").lower()
                    scale = 1.15 if codec in {"hevc", "h265", "av1", "vp9"} else 1.0
                    target_bps = max(1_000_000, int(round(source_meta.video_bit_rate * scale)))
                    bv = str(target_bps)
                else:
                    bv = "25M"
                return ["-c:v", "h264_videotoolbox", "-b:v", bv, "-allow_sw", "1", "-pix_fmt", "yuv420p"]
            return ["-c:v", "h264_videotoolbox", "-b:v", "8M", "-allow_sw", "1", "-pix_fmt", "yuv420p"]

        if "h264_nvenc" in encoders and preferred in ("auto", "nvenc"):
            if _nvenc_is_usable():
                if match_source_quality:
                    return ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "15", "-b:v", "0", "-pix_fmt", "yuv420p"]
                return ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20", "-b:v", "0", "-pix_fmt", "yuv420p"]

    if match_source_quality:
        return ["-c:v", "libx264", "-threads", "0", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-threads", "0", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]


def _select_audio_bitrate(
    source_meta: VideoMetadata | None = None,
    match_source_quality: bool = False,
) -> str:
    """Select AAC audio bitrate, matching source bitrate when `match_source_quality=True`."""
    if not match_source_quality:
        return "192k"
    if source_meta is not None and source_meta.audio_bit_rate and source_meta.audio_bit_rate > 0:
        clamped = max(128_000, min(320_000, int(source_meta.audio_bit_rate)))
        kbps = int(round(clamped / 1000.0))
        return f"{kbps}k"
    return "256k"


def _adaptive_max_dt(
    timestamps: np.ndarray,
    min_dt: float = 0.08,
    max_dt: float = 0.50,
) -> float:
    """Compute timestamp match tolerance adapted to sampled analysis cadence."""
    if timestamps.size < 2:
        return min_dt
    diffs = np.diff(timestamps)
    pos = diffs[diffs > 0]
    if pos.size == 0:
        return min_dt
    median_dt = float(np.median(pos))
    return float(np.clip(max(min_dt, 1.5 * median_dt), min_dt, max_dt))


def _nearest_by_ts(
    timestamps: np.ndarray,
    items: list[_T],
    ts: float,
    max_diff_s: float = 0.08,
) -> _T | None:
    """Find the closest item in `items` within `max_diff_s` seconds of `ts`."""
    n = timestamps.size
    if n == 0:
        return None
    idx = int(np.searchsorted(timestamps, ts))
    best_idx = -1
    best_dt = max_diff_s + 1.0
    for cand in (idx - 1, idx):
        if 0 <= cand < n:
            dt = abs(float(timestamps[cand]) - ts)
            if dt < best_dt:
                best_dt = dt
                best_idx = cand
    if best_idx >= 0 and best_dt <= max_diff_s:
        return items[best_idx]
    return None


def render_annotated_video(
    video_path: str | Path,
    output_mp4: str | Path,
    analysis: MatchAnalysis,
    start_s: float = 0.0,
    duration_s: float | None = None,
    video_encoder: str = "auto",
    show_score_hud: bool = False,
    player_names: dict[str, str] | None = None,
    court_overlay_alpha: float = 0.18,
    show_minimap_shuttle: bool = False,
    show_playtime_hud: bool = True,
    verbose: bool = True,
) -> Path:
    """Render annotated MP4 with subtle court lines, player boxes, shuttle tail, and mini-map."""
    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    names = player_names if player_names is not None else analysis.player_names
    meta = analysis.video
    w, h = meta.width, meta.height
    fps = meta.fps if meta.fps > 0 else 30.0
    clip_dur = duration_s if duration_s is not None else max(0.0, meta.duration_s - start_s)
    if clip_dur > 0:
        total_frames = max(1, int(round(clip_dur * fps)))
    else:
        total_frames = max(1, meta.nb_frames or len(analysis.frame_players))

    fp_sorted = sorted(analysis.frame_players, key=lambda fp: fp.timestamp_s)
    fp_ts = np.array([fp.timestamp_s for fp in fp_sorted], dtype=np.float64)
    fp_max_dt = _adaptive_max_dt(fp_ts)

    sh_sorted = sorted(analysis.shuttle_track, key=lambda sp: sp.timestamp_s)
    sh_ts = np.array([sp.timestamp_s for sp in sh_sorted], dtype=np.float64)
    sh_max_dt = _adaptive_max_dt(sh_ts)
    sh_diffs = np.diff(sh_ts) if sh_ts.size >= 2 else np.empty(0, dtype=np.float64)
    sh_pos = sh_diffs[sh_diffs > 0]
    sh_median_dt = float(np.median(sh_pos)) if sh_pos.size > 0 else (1.0 / fps)
    shuttle_gap_s = max(0.12, 2.5 * sh_median_dt)

    points_by_rally = {p.rally_idx: p for p in analysis.points}

    all_shots: list[ShotMetrics] = []
    for r in analysis.rallies:
        all_shots.extend(r.shots)

    # Encode via ffmpeg pipe (preserve audio clip segment when available)
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-"]
    if meta.has_audio:
        if start_s > 0:
            cmd.extend(["-ss", f"{start_s:.6f}"])
        if duration_s is not None:
            cmd.extend(["-t", f"{duration_s:.6f}"])
        cmd.extend(["-i", str(video_path), "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-shortest"])
    else:
        cmd.extend(["-map", "0:v:0"])
    enc_args = _select_video_encoder_args(video_encoder)
    enc_name = enc_args[1] if len(enc_args) > 1 else video_encoder
    cmd.extend(enc_args)
    cmd.append(str(out_path))

    court_polys = [
        _sample_line_polyline(analysis.calibration, p0, p1, steps=24).astype(np.int32)
        for p0, p1 in COURT_LINES_3D
    ]
    net_polys = [
        _sample_line_polyline(analysis.calibration, p0, p1, steps=16).astype(np.int32)
        for p0, p1 in NET_LINES_3D
    ]

    if verbose:
        print(
            f"[Render] Encoding {out_path} (encoder={enc_name}, ~{total_frames} frames)...",
            flush=True,
        )

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    trail: deque[tuple[int, int]] = deque(maxlen=12)
    last_shuttle_ts = -1e9
    last_shuttle_an_fidx = -999
    last_shuttle_px: tuple[int, int] | None = None
    minimap_shuttle_trail: deque[tuple[float, float, float | None]] = deque(maxlen=12)
    last_mm_ts = -1e9
    last_mm_an_fidx = -999
    last_mm_xy: tuple[float, float] | None = None
    render_t0 = time.perf_counter()
    last_log = render_t0
    rendered_frames = 0

    try:
        with VideoReader(video_path, start_s=start_s, duration_s=duration_s, metadata=meta) as reader:
            for _, ts, frame in reader:
                canvas = draw_court_overlay(
                    frame,
                    analysis.calibration,
                    draw_labels=False,
                    alpha=court_overlay_alpha,
                    line_thickness=1,
                    court_polys=court_polys,
                    net_polys=net_polys,
                )
                fp = _nearest_by_ts(fp_ts, fp_sorted, ts, max_diff_s=fp_max_dt)
                players = fp.players if fp is not None else []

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
                    x1, y1, x2, y2 = [int(round(v)) for v in p.bbox_xyxy]
                    color = _slot_color(p)
                    name = _display_name(p.slot_label, names)
                    label = f"{name} (hold)" if p.is_occluded else f"{name} {p.speed_mps:.1f}m/s"
                    pos = (x1, max(20, y1 - 6))
                    cv2.putText(
                        canvas,
                        label,
                        pos,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (12, 16, 20),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        canvas,
                        label,
                        pos,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        color,
                        1,
                        cv2.LINE_AA,
                    )

                sp = _nearest_by_ts(sh_ts, sh_sorted, ts, max_diff_s=sh_max_dt)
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

                if show_minimap_shuttle:
                    if sp is not None and sp.visible and sp.court_xy is not None:
                        cx, cy = float(sp.court_xy[0]), float(sp.court_xy[1])
                        if (ts - last_mm_ts) > shuttle_gap_s or (
                            last_mm_xy is not None
                            and float(np.hypot(cx - last_mm_xy[0], cy - last_mm_xy[1])) > 3.5
                        ):
                            minimap_shuttle_trail.clear()
                        if not minimap_shuttle_trail or sp.frame_idx != last_mm_an_fidx:
                            minimap_shuttle_trail.append((cx, cy, sp.height_m))
                            last_mm_an_fidx = sp.frame_idx
                        last_mm_ts = ts
                        last_mm_xy = (cx, cy)
                    elif (ts - last_mm_ts) > shuttle_gap_s:
                        minimap_shuttle_trail.clear()

                active_shot: ShotMetrics | None = None
                if show_score_hud:
                    active_shot = _draw_score_hud(canvas, analysis, ts, all_shots, points_by_rally)

                if show_playtime_hud and analysis.playtime_segments:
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
                    _draw_playtime_badge(
                        canvas,
                        is_active=is_active,
                        cum_play_s=cum_play,
                        total_play_s=total_play,
                        seg_num=seg_num,
                        total_segs=len(segs),
                        top_y=96 if show_score_hud else 24,
                    )

                _draw_minimap(
                    canvas,
                    players,
                    active_shot,
                    player_names=names,
                    top_y=96 if show_score_hud else 24,
                    shuttle_trail=(
                        list(minimap_shuttle_trail)
                        if (show_minimap_shuttle and minimap_shuttle_trail)
                        else None
                    ),
                )
                proc.stdin.write(canvas.tobytes())
                rendered_frames += 1
                now = time.perf_counter()
                if verbose and (now - last_log) >= 5.0:
                    elapsed = max(1e-3, now - render_t0)
                    enc_fps = rendered_frames / elapsed
                    pct = min(100.0, 100.0 * rendered_frames / total_frames)
                    eta = max(0.0, (total_frames - rendered_frames) / max(1e-3, enc_fps))
                    print(
                        f"  [Render] {rendered_frames}/{total_frames} frames ({pct:.1f}%) | "
                        f"{enc_fps:.1f} fps | elapsed {_fmt_duration(elapsed)} | ETA {_fmt_duration(eta)}",
                        flush=True,
                    )
                    last_log = now
    finally:
        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg rendering failed (exit {rc}): {stderr_bytes.decode(errors='ignore')}")

    if verbose:
        elapsed = max(1e-3, time.perf_counter() - render_t0)
        print(
            f"  [Render] Done: {rendered_frames} frames in {_fmt_duration(elapsed)} "
            f"({rendered_frames / elapsed:.1f} fps) -> {out_path}",
            flush=True,
        )

    return out_path


def _export_segments_and_concat(
    vpath: Path,
    out_path: Path,
    intervals: list[tuple[float, float]],
    has_audio: bool,
    enc_args: list[str],
    audio_bitrate: str,
    log_prefix: str = "[Export]",
    overlay_png: Path | None = None,
    overlay_xy: tuple[int, int] | None = None,
    verbose: bool = True,
) -> None:
    """Encode each interval independently with fast input seeking (O(1) RAM) and concat losslessly."""
    n_seg = len(intervals)
    t0 = time.perf_counter()
    last_log = t0

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dir = Path(tmpdir)
        seg_paths: list[Path] = []
        for idx, (a, b) in enumerate(intervals):
            seg_dur = max(1e-3, b - a)
            seg_out = out_path if n_seg == 1 else (tmp_dir / f"seg_{idx:04d}.mp4")
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-ss",
                f"{a:.4f}",
                "-t",
                f"{seg_dur:.4f}",
                "-i",
                str(vpath),
            ]
            if overlay_png is not None and overlay_xy is not None:
                bx, by = overlay_xy
                cmd.extend(
                    [
                        "-i",
                        str(overlay_png),
                        "-filter_complex",
                        f"[0:v:0][1:v]overlay=x={bx}:y={by}:format=yuv420[outv]",
                        "-map",
                        "[outv]",
                    ]
                )
            else:
                cmd.extend(["-map", "0:v:0"])
            if has_audio:
                cmd.extend(["-map", "0:a:0", "-c:a", "aac", "-b:a", audio_bitrate])
            cmd.extend(enc_args)
            cmd.extend(["-video_track_timescale", "90000"])
            if n_seg == 1:
                cmd.extend(["-movflags", "+faststart"])
            cmd.append(str(seg_out))

            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"ffmpeg segment {idx + 1}/{n_seg} failed (exit {proc.returncode}): {proc.stderr}"
                )
            seg_paths.append(seg_out)

            now = time.perf_counter()
            if verbose and n_seg > 1 and ((now - last_log) >= 5.0 or idx == n_seg - 1):
                elapsed = max(1e-3, now - t0)
                done = idx + 1
                pct = 100.0 * done / n_seg
                eta = max(0.0, (n_seg - done) * (elapsed / done))
                print(
                    f"  {log_prefix} Segment {done}/{n_seg} ({pct:.0f}%) | "
                    f"elapsed {_fmt_duration(elapsed)} | ETA {_fmt_duration(eta)}",
                    flush=True,
                )
                last_log = now

        if n_seg > 1:
            concat_list = tmp_dir / "segments.txt"
            concat_list.write_text(
                "\n".join(f"file '{sp.name}'" for sp in seg_paths) + "\n",
                encoding="utf-8",
            )
            stitch_cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
            proc = subprocess.run(stitch_cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg concat stitch failed (exit {proc.returncode}): {proc.stderr}")


def export_playtime_video(
    video_path: str | Path,
    output_mp4: str | Path,
    segments: list[PlaytimeSegment],
    video_encoder: str = "auto",
    pad_s: float = 0.0,
    verbose: bool = True,
) -> Path:
    """Export an upright H.264/AAC MP4 containing only active playtime segments."""
    if not segments:
        raise ValueError("Cannot export playtime video: no playtime segments provided.")

    vpath = Path(video_path)
    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = probe_video(vpath)
    dur_max = meta.duration_s if meta.duration_s > 0 else max(s.end_s for s in segments) + pad_s

    intervals: list[tuple[float, float]] = []
    for seg in sorted(segments, key=lambda s: s.start_s):
        a = max(0.0, float(seg.start_s) - max(0.0, pad_s))
        b = min(dur_max, float(seg.end_s) + max(0.0, pad_s))
        if b - a <= 1e-3:
            continue
        if intervals and a <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], b))
        else:
            intervals.append((a, b))

    if not intervals:
        raise ValueError("No non-empty playtime intervals remain after clamping.")

    enc_args = _select_video_encoder_args(video_encoder)
    enc_name = enc_args[1] if len(enc_args) > 1 else video_encoder
    total_out_s = sum(b - a for a, b in intervals)
    if verbose:
        print(
            f"[TrimIdle] Exporting {len(intervals)} active segments ({_fmt_duration(total_out_s)}) "
            f"with {enc_name} -> {out_path}",
            flush=True,
        )

    _export_segments_and_concat(
        vpath=vpath,
        out_path=out_path,
        intervals=intervals,
        has_audio=meta.has_audio,
        enc_args=enc_args,
        audio_bitrate="192k",
        log_prefix="[TrimIdle]",
        verbose=verbose,
    )
    return out_path
