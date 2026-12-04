"""Annotated video renderer with court wireframe, player tracking, shuttle tail, and 2D mini-map."""

from __future__ import annotations

import subprocess
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from goodminton.calibration.court_model import (
    COURT_LENGTH_M,
    COURT_LINES_3D,
    COURT_WIDTH_M,
    NET_Y_M,
)
from goodminton.calibration.geometry import draw_court_overlay
from goodminton.core.types import MatchAnalysis, PlayerDetection, ShotMetrics
from goodminton.video.reader import VideoReader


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
) -> None:
    h, w = frame.shape[:2]
    map_w = max(140, int(w * 0.19))
    map_h = int(map_w * (COURT_LENGTH_M / COURT_WIDTH_M))
    pad = 16
    x0 = w - map_w - pad
    y0 = 96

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

    for p in players:
        px, py = to_px(p.court_xy[0], p.court_xy[1])
        color = _slot_color(p)
        if p.is_occluded:
            cv2.circle(frame, (px, py), 6, color, 2, cv2.LINE_AA)
        else:
            cv2.circle(frame, (px, py), 6, color, -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 6, (255, 255, 255), 1, cv2.LINE_AA)

    if active_shot and active_shot.start_pos_3d and active_shot.landing_xy:
        s_pt = to_px(active_shot.start_pos_3d[0], active_shot.start_pos_3d[1])
        e_pt = to_px(active_shot.landing_xy[0], active_shot.landing_xy[1])
        cv2.line(frame, s_pt, e_pt, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, e_pt, 4, (0, 255, 255), -1)


def _select_video_encoder_args(preferred: str = "auto") -> list[str]:
    """Select Apple Silicon VideoToolbox hardware H.264 encoder when available, else multi-threaded libx264."""
    if preferred in ("auto", "videotoolbox"):
        try:
            proc = subprocess.run(
                ["ffmpeg", "-v", "quiet", "-encoders"],
                capture_output=True,
                text=True,
                check=False,
            )
            if "h264_videotoolbox" in proc.stdout:
                return ["-c:v", "h264_videotoolbox", "-b:v", "8M", "-allow_sw", "1", "-pix_fmt", "yuv420p"]
        except Exception:
            pass
    return ["-c:v", "libx264", "-threads", "0", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]


def render_annotated_video(
    video_path: str | Path,
    output_mp4: str | Path,
    analysis: MatchAnalysis,
    start_s: float = 0.0,
    duration_s: float | None = None,
    video_encoder: str = "auto",
) -> Path:
    """Render annotated MP4 with court wireframe, players, shuttle tail, HUD, and mini-map."""
    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta = analysis.video
    w, h = meta.width, meta.height
    fps = meta.fps if meta.fps > 0 else 30.0

    players_by_frame = {fp.frame_idx: fp.players for fp in analysis.frame_players}
    shuttle_by_frame = {sp.frame_idx: sp for sp in analysis.shuttle_track}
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
    cmd.extend(_select_video_encoder_args(video_encoder))
    cmd.append(str(out_path))

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    trail: deque[tuple[int, int]] = deque(maxlen=12)
    last_shuttle_fidx = -999
    last_shuttle_px: tuple[int, int] | None = None

    try:
        with VideoReader(video_path, start_s=start_s, duration_s=duration_s, metadata=meta) as reader:
            for f_idx, ts, frame in reader:
                canvas = draw_court_overlay(frame, analysis.calibration, draw_labels=False)
                players = players_by_frame.get(f_idx, [])

                for p in players:
                    x1, y1, x2, y2 = [int(round(v)) for v in p.bbox_xyxy]
                    color = _slot_color(p)
                    if p.is_occluded:
                        _draw_dashed_rect(canvas, (x1, y1), (x2, y2), color, thickness=1, dash=9)
                        label = f"{p.slot_label} (hold)"
                    else:
                        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
                        label = f"{p.slot_label} {p.speed_mps:.1f}m/s"
                    cv2.putText(
                        canvas,
                        label,
                        (x1, max(22, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        color,
                        2,
                        cv2.LINE_AA,
                    )

                sp = shuttle_by_frame.get(f_idx)
                if sp is not None and sp.visible and sp.x is not None and sp.y is not None:
                    pt_px = (int(round(sp.x)), int(round(sp.y)))
                    if (f_idx - last_shuttle_fidx) > 4 or (
                        last_shuttle_px is not None
                        and np.hypot(pt_px[0] - last_shuttle_px[0], pt_px[1] - last_shuttle_px[1]) > 220.0
                    ):
                        trail.clear()
                    trail.append(pt_px)
                    last_shuttle_fidx = f_idx
                    last_shuttle_px = pt_px
                    for ti in range(1, len(trail)):
                        alpha = ti / len(trail)
                        cv2.line(canvas, trail[ti - 1], trail[ti], (0, int(255 * alpha), 255), 2, cv2.LINE_AA)
                    cv2.circle(canvas, pt_px, 7, (0, 255, 255), 2, cv2.LINE_AA)
                elif (f_idx - last_shuttle_fidx) > 4:
                    trail.clear()

                # Determine current rally, score, and active/latest shot speed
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
                            near_sc, far_sc = pt.near_score, pt.far_score

                active_shot: ShotMetrics | None = None
                for s in all_shots:
                    if s.start_s <= ts <= s.end_s:
                        active_shot = s
                        break
                    if s.end_s <= ts:
                        active_shot = s

                # Top HUD bar
                hud = canvas.copy()
                cv2.rectangle(hud, (12, 12), (w - 12, 80), (15, 22, 28), -1)
                cv2.addWeighted(hud, 0.75, canvas, 0.25, 0, canvas)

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
                    canvas,
                    f"SCORE  Near {near_sc} - {far_sc} Far   |   Rallies: {rally_num}/{analysis.rally_count}",
                    (28, 42),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72,
                    (240, 248, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    f"Shot Speed: {spd_txt}   |   Peak: {peak_txt}",
                    (28, 68),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (56, 230, 170),
                    2,
                    cv2.LINE_AA,
                )

                _draw_minimap(canvas, players, active_shot)
                proc.stdin.write(canvas.tobytes())
    finally:
        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg rendering failed (exit {rc}): {stderr_bytes.decode(errors='ignore')}")

    return out_path
