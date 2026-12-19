"""Court movement heatmap generator rendered in calibrated BWF doubles court coordinates."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from goodminton.analytics.playtime import filter_active_frames
from goodminton.calibration.court_model import (
    COURT_LENGTH_M,
    COURT_LINES_3D,
    COURT_WIDTH_M,
    NET_Y_M,
)
from goodminton.core.types import FramePlayers, MatchAnalysis, PlaytimeSegment
from goodminton.players.slot_tracker import _bbox_iou
from goodminton.video.reader import probe_video, read_frame_at
from goodminton.viz.renderer import _SLOT_COLORS

MARGIN_X_M = 0.80
MARGIN_Y_M = 1.00
TOTAL_W_M = COURT_WIDTH_M + 2.0 * MARGIN_X_M   # 7.70 m
TOTAL_H_M = COURT_LENGTH_M + 2.0 * MARGIN_Y_M  # 15.40 m (exact 1:2 aspect ratio)

_SLOT_ORDER = ("Near-1", "Near-2", "Far-1", "Far-2")
_SINGLES_SLOT_ORDER = ("Near-1", "Far-1")


def _active_slot_order(analysis: MatchAnalysis) -> tuple[str, ...]:
    if analysis.match_type == "singles":
        return _SINGLES_SLOT_ORDER
    return _SLOT_ORDER


def _court_to_pixel(cx: float, cy: float, width_px: int, height_px: int) -> tuple[float, float]:
    px = ((cx + MARGIN_X_M) / TOTAL_W_M) * (width_px - 1)
    py = (1.0 - (cy + MARGIN_Y_M) / TOTAL_H_M) * (height_px - 1)
    return px, py


def _build_density_map(
    points_xy_w: list[tuple[float, float, float]],
    width_px: int,
    height_px: int,
    sigma_m: float = 0.42,
) -> np.ndarray:
    """Compute a normalized, Gaussian-smoothed [0, 1] movement density grid."""
    grid = np.zeros((height_px, width_px), dtype=np.float32)
    if not points_xy_w:
        return grid

    pts = np.asarray(points_xy_w, dtype=np.float64)
    xs = np.rint(((pts[:, 0] + MARGIN_X_M) / TOTAL_W_M) * (width_px - 1)).astype(np.int32)
    ys = np.rint((1.0 - (pts[:, 1] + MARGIN_Y_M) / TOTAL_H_M) * (height_px - 1)).astype(np.int32)
    ws = pts[:, 2].astype(np.float32)

    valid = (xs >= 0) & (xs < width_px) & (ys >= 0) & (ys < height_px) & (ws > 0.0)
    if not np.any(valid):
        return grid

    np.add.at(grid, (ys[valid], xs[valid]), ws[valid])

    px_per_m = width_px / TOTAL_W_M
    sigma_px = max(1.0, float(sigma_m) * px_per_m)
    blurred = cv2.GaussianBlur(grid, (0, 0), sigmaX=sigma_px, sigmaY=sigma_px)

    pos = blurred[blurred > 1e-9]
    if pos.size == 0:
        return np.zeros((height_px, width_px), dtype=np.float32)

    ref = float(np.percentile(pos, 99.5))
    if ref < 1e-6:
        ref = float(np.max(pos))
    if ref <= 1e-9:
        return np.zeros((height_px, width_px), dtype=np.float32)

    norm = np.clip(blurred / ref, 0.0, 1.0)
    return np.power(norm, 0.65).astype(np.float32)


def _fmt_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    mins, s = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m{s:02d}s"
    hrs, m = divmod(mins, 60)
    return f"{hrs}h{m:02d}m{s:02d}s"


def _select_heatmap_frames(
    analysis: MatchAnalysis,
    playtime_only: bool,
) -> tuple[list[FramePlayers], bool]:
    """Return active-playtime frames when enabled and segments exist, else all frames."""
    if playtime_only and analysis.playtime_segments:
        return filter_active_frames(analysis.frame_players, analysis.playtime_segments), True
    return analysis.frame_players, False


def _segment_index_for_ts(ts: float, starts: np.ndarray, ends: np.ndarray) -> int:
    idx = int(np.searchsorted(starts, ts, side="right")) - 1
    if idx >= 0 and ts <= ends[idx]:
        return idx
    return -1


def _compute_slot_stats(
    analysis: MatchAnalysis,
    frame_players: list[FramePlayers] | None = None,
    playtime_segments: list[PlaytimeSegment] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute per-slot court movement distance, speed stats, and frame count."""
    frames = analysis.frame_players if frame_players is None else frame_players
    has_segs = bool(playtime_segments)
    starts = np.array([s.start_s for s in playtime_segments], dtype=np.float64) if playtime_segments else np.zeros(0)
    ends = np.array([s.end_s for s in playtime_segments], dtype=np.float64) if playtime_segments else np.zeros(0)

    samples: dict[str, list[tuple[int, float, float, float, float, bool, int]]] = defaultdict(list)
    for fp in sorted(frames, key=lambda x: x.frame_idx):
        seg_idx = _segment_index_for_ts(fp.timestamp_s, starts, ends) if has_segs else 0
        for p in fp.players:
            samples[p.slot_label].append(
                (
                    fp.frame_idx,
                    fp.timestamp_s,
                    float(p.court_xy[0]),
                    float(p.court_xy[1]),
                    float(p.speed_mps),
                    bool(p.is_occluded),
                    seg_idx,
                )
            )

    stats: dict[str, dict[str, float]] = {}
    for slot, rows in samples.items():
        dist = 0.0
        for i in range(1, len(rows)):
            dt = rows[i][1] - rows[i - 1][1]
            same_seg = (not has_segs) or (rows[i][6] >= 0 and rows[i][6] == rows[i - 1][6])
            if same_seg and 0.0 <= dt <= 1.0:
                dist += float(np.hypot(rows[i][2] - rows[i - 1][2], rows[i][3] - rows[i - 1][3]))
        speeds = [r[4] for r in rows]
        stats[slot] = {
            "distance_m": dist,
            "avg_speed_mps": float(np.mean(speeds)) if speeds else 0.0,
            "max_speed_mps": float(np.max(speeds)) if speeds else 0.0,
            "frames": float(len(rows)),
        }
    return stats


def _fit_text(
    text: str,
    max_width_px: int,
    font: int = cv2.FONT_HERSHEY_SIMPLEX,
    start_scale: float = 0.60,
    thickness: int = 1,
) -> tuple[float, int, int]:
    """Return a font scale fitting inside `max_width_px` along with text (w, h)."""
    scale = start_scale
    while scale > 0.34:
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        if tw <= max_width_px:
            return scale, tw, th
        scale -= 0.04
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    return scale, tw, th


def _resize_thumb_fit(crop_bgr: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    """Resize a BGR crop preserving aspect ratio to fit inside (max_w, max_h)."""
    ch, cw = crop_bgr.shape[:2]
    if ch <= 0 or cw <= 0 or max_w <= 0 or max_h <= 0:
        return crop_bgr
    scale = min(max_w / cw, max_h / ch)
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    return cv2.resize(crop_bgr, (nw, nh), interpolation=interp)


def extract_player_thumbnails(
    analysis: MatchAnalysis,
    video_path: str | Path | None = None,
    max_candidates_per_slot: int = 3,
) -> dict[str, np.ndarray]:
    """Extract sharp, unoccluded BGR crop thumbnails for each player slot from the source video."""
    vpath = Path(video_path) if video_path is not None else Path(analysis.video.path)
    if not vpath.exists():
        return {}
    try:
        meta = probe_video(vpath)
    except Exception:
        return {}

    slot_order = _active_slot_order(analysis)
    scored_by_slot: dict[str, list[tuple[float, float, tuple[float, float, float, float]]]] = {
        slot: [] for slot in slot_order
    }
    for fp in analysis.frame_players:
        for p in fp.players:
            if p.slot_label not in scored_by_slot or p.is_occluded:
                continue
            x1, y1, x2, y2 = p.bbox_xyxy
            bw = x2 - x1
            bh = y2 - y1
            if bw < 10.0 or bh < 20.0:
                continue

            max_iou = max(
                (
                    _bbox_iou(p.bbox_xyxy, other.bbox_xyxy)
                    for other in fp.players
                    if other is not p
                ),
                default=0.0,
            )
            score = 1.5 * float(p.confidence) + 0.35 * float(np.log1p(bw * bh))
            score -= 3.0 * max_iou
            score -= 0.25 * min(float(p.speed_mps), 4.0)
            if x1 < 8.0 or y1 < 8.0 or x2 > meta.width - 8.0 or y2 > meta.height - 8.0:
                score -= 1.5
            aspect = bh / bw
            if 1.4 <= aspect <= 3.4:
                score += 0.4
            kps = p.keypoints_xyc
            if len(kps) > 12 and all(kps[idx][2] > 0.4 for idx in (5, 6, 11, 12)):
                score += 0.5

            scored_by_slot[p.slot_label].append((score, float(fp.timestamp_s), p.bbox_xyxy))

    chosen_cands: dict[str, list[tuple[float, float, tuple[float, float, float, float]]]] = {}
    for slot, cands in scored_by_slot.items():
        if not cands:
            continue
        cands.sort(key=lambda item: item[0], reverse=True)
        picked: list[tuple[float, float, tuple[float, float, float, float]]] = []
        for cand in cands:
            if all(abs(cand[1] - prev[1]) >= 2.0 for prev in picked):
                picked.append(cand)
                if len(picked) >= max_candidates_per_slot:
                    break
        chosen_cands[slot] = picked

    frame_cache: dict[float, np.ndarray | None] = {}
    thumbnails: dict[str, np.ndarray] = {}
    for slot, cands in chosen_cands.items():
        best_rank = -float("inf")
        best_crop: np.ndarray | None = None
        for score, ts, bbox in cands:
            ts_key = round(ts, 2)
            if ts_key not in frame_cache:
                try:
                    frame_cache[ts_key] = read_frame_at(vpath, ts, metadata=meta)
                except Exception:
                    frame_cache[ts_key] = None
            frame = frame_cache[ts_key]
            if frame is None:
                continue

            fh, fw = frame.shape[:2]
            x1, y1, x2, y2 = bbox
            bw = x2 - x1
            bh = y2 - y1
            cx0 = max(0, int(round(x1 - 0.12 * bw)))
            cx1 = min(fw, int(round(x2 + 0.12 * bw)))
            cy0 = max(0, int(round(y1 - 0.10 * bh)))
            cy1 = min(fh, int(round(y2 + 0.06 * bh)))
            if cx1 <= cx0 + 4 or cy1 <= cy0 + 4:
                continue

            crop = frame[cy0:cy1, cx0:cx1].copy()
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            rank = float(np.log1p(max(0.0, sharpness))) * 0.4 + score
            if rank > best_rank:
                best_rank = rank
                best_crop = crop

        if best_crop is not None:
            thumbnails[slot] = best_crop

    return thumbnails


def _render_court_panel(
    points_xy_w: list[tuple[float, float, float]],
    panel_w: int = 280,
    panel_h: int = 560,
    title: str = "",
    subtitle_top: str = "",
    subtitle_bot: str = "",
    accent_bgr: tuple[int, int, int] | None = None,
    sigma_m: float = 0.42,
    draw_centroid: bool = False,
    player_image: np.ndarray | None = None,
    header_h: int | None = None,
) -> np.ndarray:
    """Render one card containing header, BWF court heatmap canvas, and footer stats."""
    pad_x = 12
    eff_header_h = 52 if header_h is None else header_h
    footer_h = 50
    card_w = panel_w + 2 * pad_x
    card_h = eff_header_h + panel_h + footer_h

    card = np.full((card_h, card_w, 3), (18, 24, 30), dtype=np.uint8)
    cv2.rectangle(card, (0, 0), (card_w - 1, card_h - 1), (42, 54, 68), 1)

    # Header
    font = cv2.FONT_HERSHEY_SIMPLEX
    border_col = accent_bgr if accent_bgr is not None else (180, 195, 210)
    if player_image is not None:
        max_th = max(24, eff_header_h - 16)
        max_tw = max(24, int(max_th * 0.90))
        thumb = _resize_thumb_fit(player_image, max_tw, max_th)
        th_img, tw_img = thumb.shape[:2]
        ty = (eff_header_h - th_img) // 2
        if not title:
            tx = (card_w - tw_img) // 2
        else:
            tx = pad_x + 4
        card[ty : ty + th_img, tx : tx + tw_img] = thumb
        cv2.rectangle(card, (tx - 1, ty - 1), (tx + tw_img, ty + th_img), (235, 242, 248), 1)
        cv2.rectangle(card, (tx - 2, ty - 2), (tx + tw_img + 1, ty + th_img + 1), border_col, 2)

        if title:
            text_x = tx + tw_img + 12
            max_text_w = max(40, card_w - text_x - pad_x)
            title_scale, _, th = _fit_text(title, max_text_w, font, start_scale=0.62, thickness=2)
            cv2.putText(
                card,
                title,
                (text_x, (eff_header_h + th) // 2),
                font,
                title_scale,
                (240, 246, 252),
                2,
                cv2.LINE_AA,
            )
    else:
        text_x = pad_x + 4
        if accent_bgr is not None:
            dot_cx = pad_x + 10
            dot_cy = eff_header_h // 2
            cv2.circle(card, (dot_cx, dot_cy), 6, accent_bgr, -1, cv2.LINE_AA)
            cv2.circle(card, (dot_cx, dot_cy), 6, (245, 248, 250), 1, cv2.LINE_AA)
            text_x = dot_cx + 14

        if title:
            title_scale, _, th = _fit_text(
                title, card_w - text_x - pad_x, font, start_scale=0.62, thickness=2
            )
            cv2.putText(
                card,
                title,
                (text_x, (eff_header_h + th) // 2),
                font,
                title_scale,
                (240, 246, 252),
                2,
                cv2.LINE_AA,
            )

    # Court canvas
    court = np.full((panel_h, panel_w, 3), (22, 42, 34), dtype=np.uint8)
    cx0, cy1 = _court_to_pixel(0.0, 0.0, panel_w, panel_h)
    cx1, cy0 = _court_to_pixel(COURT_WIDTH_M, COURT_LENGTH_M, panel_w, panel_h)
    cv2.rectangle(
        court,
        (int(round(cx0)), int(round(cy0))),
        (int(round(cx1)), int(round(cy1))),
        (28, 108, 66),
        -1,
    )

    norm = _build_density_map(points_xy_w, panel_w, panel_h, sigma_m=sigma_m)
    if float(np.max(norm)) > 1e-6:
        heat_u8 = (norm * 255.0).astype(np.uint8)
        colored = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)
        alpha = np.clip((norm - 0.04) / 0.96, 0.0, 0.86)[..., None]
        court = np.clip(
            court.astype(np.float32) * (1.0 - alpha) + colored.astype(np.float32) * alpha,
            0.0,
            255.0,
        ).astype(np.uint8)

    # Crisp BWF court markings & net on top
    for p0, p1 in COURT_LINES_3D:
        u0, v0 = _court_to_pixel(p0[0], p0[1], panel_w, panel_h)
        u1, v1 = _court_to_pixel(p1[0], p1[1], panel_w, panel_h)
        cv2.line(
            court,
            (int(round(u0)), int(round(v0))),
            (int(round(u1)), int(round(v1))),
            (235, 242, 238),
            1,
            cv2.LINE_AA,
        )
    nu0, nv0 = _court_to_pixel(0.0, NET_Y_M, panel_w, panel_h)
    nu1, nv1 = _court_to_pixel(COURT_WIDTH_M, NET_Y_M, panel_w, panel_h)
    cv2.line(
        court,
        (int(round(nu0)), int(round(nv0))),
        (int(round(nu1)), int(round(nv1))),
        (56, 189, 248),
        2,
        cv2.LINE_AA,
    )

    if points_xy_w:
        if draw_centroid:
            pts_arr = np.asarray(points_xy_w, dtype=np.float64)
            w_sum = float(np.sum(pts_arr[:, 2]))
            if w_sum > 1e-9:
                mx = float(np.sum(pts_arr[:, 0] * pts_arr[:, 2]) / w_sum)
                my = float(np.sum(pts_arr[:, 1] * pts_arr[:, 2]) / w_sum)
                mu, mv = _court_to_pixel(mx, my, panel_w, panel_h)
                cpx = (int(np.clip(round(mu), 6, panel_w - 7)), int(np.clip(round(mv), 6, panel_h - 7)))
                cv2.circle(court, cpx, 7, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.line(court, (cpx[0] - 10, cpx[1]), (cpx[0] + 10, cpx[1]), (255, 255, 255), 1, cv2.LINE_AA)
                cv2.line(court, (cpx[0], cpx[1] - 10), (cpx[0], cpx[1] + 10), (255, 255, 255), 1, cv2.LINE_AA)
    else:
        msg = "No tracking data"
        ms, mw, mh = _fit_text(msg, panel_w - 24, font, start_scale=0.52, thickness=1)
        cv2.putText(
            court,
            msg,
            ((panel_w - mw) // 2, (panel_h + mh) // 2),
            font,
            ms,
            (205, 215, 222),
            1,
            cv2.LINE_AA,
        )

    card[eff_header_h : eff_header_h + panel_h, pad_x : pad_x + panel_w] = court
    cv2.rectangle(
        card,
        (pad_x - 1, eff_header_h - 1),
        (pad_x + panel_w, eff_header_h + panel_h),
        (55, 70, 84),
        1,
    )

    # Two-line footer stats
    foot_y0 = eff_header_h + panel_h
    if subtitle_top:
        s1, _, _ = _fit_text(subtitle_top, card_w - 2 * pad_x, font, start_scale=0.45, thickness=1)
        cv2.putText(
            card,
            subtitle_top,
            (pad_x + 2, foot_y0 + 20),
            font,
            s1,
            (210, 222, 232),
            1,
            cv2.LINE_AA,
        )
    if subtitle_bot:
        s2, _, _ = _fit_text(subtitle_bot, card_w - 2 * pad_x, font, start_scale=0.43, thickness=1)
        cv2.putText(
            card,
            subtitle_bot,
            (pad_x + 2, foot_y0 + 40),
            font,
            s2,
            (150, 170, 186),
            1,
            cv2.LINE_AA,
        )

    return card


def _draw_colorbar(canvas: np.ndarray, x0: int, y0: int, bar_w: int = 180, bar_h: int = 14) -> None:
    grad = np.linspace(0, 255, bar_w, dtype=np.uint8)[None, :]
    grad = np.repeat(grad, bar_h, axis=0)
    bar = cv2.applyColorMap(grad, cv2.COLORMAP_TURBO)
    canvas[y0 : y0 + bar_h, x0 : x0 + bar_w] = bar
    cv2.rectangle(canvas, (x0, y0), (x0 + bar_w - 1, y0 + bar_h - 1), (110, 125, 140), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "Low", (x0 - 34, y0 + bar_h - 2), font, 0.42, (185, 198, 210), 1, cv2.LINE_AA)
    cv2.putText(canvas, "High", (x0 + bar_w + 8, y0 + bar_h - 2), font, 0.42, (185, 198, 210), 1, cv2.LINE_AA)


def _slot_card_title(
    slot: str,
    names: dict[str, str] | None,
    has_image: bool,
) -> str:
    """Resolve card header text: show user-supplied name if provided, else omit when image exists."""
    user_name = (names.get(slot) or "").strip() if names else ""
    if user_name:
        if has_image or user_name == slot:
            return user_name
        return f"{user_name} ({slot})"
    return "" if has_image else slot


def render_player_heatmap(
    analysis: MatchAnalysis,
    output_path: str | Path,
    player_names: dict[str, str] | None = None,
    sigma_m: float = 0.42,
    split_players: bool = False,
    video_path: str | Path | None = None,
    player_images: dict[str, np.ndarray] | None = None,
    playtime_only: bool = True,
) -> dict[str, Path]:
    """Render a 5-panel BWF court movement heatmap PNG (and optional per-player splits)."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    names = player_names if player_names is not None else analysis.player_names
    thumbs = (
        extract_player_thumbnails(analysis, video_path=video_path)
        if player_images is None
        else player_images
    )
    card_header_h = 116 if thumbs else 52
    split_header_h = 152 if thumbs else 52

    active_frames, used_playtime = _select_heatmap_frames(analysis, playtime_only)

    slot_order = _active_slot_order(analysis)
    points_by_slot: dict[str, list[tuple[float, float, float]]] = {s: [] for s in slot_order}
    all_points: list[tuple[float, float, float]] = []

    for fp in active_frames:
        for p in fp.players:
            w = 0.25 if p.is_occluded else 1.0
            pt = (float(p.court_xy[0]), float(p.court_xy[1]), w)
            all_points.append(pt)
            if p.slot_label in points_by_slot:
                points_by_slot[p.slot_label].append(pt)

    stats = _compute_slot_stats(
        analysis,
        frame_players=active_frames,
        playtime_segments=analysis.playtime_segments if used_playtime else None,
    )
    total_dist = sum(v["distance_m"] for v in stats.values())
    total_frames = len(active_frames)
    if used_playtime:
        play_s = (
            analysis.total_playtime_s
            if analysis.total_playtime_s > 0
            else sum(s.duration_s for s in analysis.playtime_segments)
        )
        total_dur_s = (
            analysis.video.duration_s
            if analysis.video.duration_s > 0
            else (
                max(0.0, analysis.frame_players[-1].timestamp_s - analysis.frame_players[0].timestamp_s)
                if len(analysis.frame_players) >= 2
                else play_s
            )
        )
        pct = (100.0 * play_s / total_dur_s) if total_dur_s > 0 else 0.0
        play_str = _fmt_duration(play_s)
        total_str = _fmt_duration(total_dur_s)
        n_rallies = len(analysis.playtime_segments)
        all_sub_bot = f"Active: {play_str} / {total_str} ({pct:.0f}%)"
        match_label = "Singles (1v1)" if analysis.match_type == "singles" else "Doubles (2v2)"
        meta_txt = (
            f"{match_label}   |   Court: 6.10 x 13.40 m (Far top / Near bottom)   |   "
            f"Playtime: {play_str} / {total_str} ({pct:.1f}%, {n_rallies} rallies)"
        )
    else:
        dur_s = (
            max(0.0, active_frames[-1].timestamp_s - active_frames[0].timestamp_s)
            if total_frames >= 2
            else analysis.video.duration_s
        )
        all_sub_bot = f"{total_frames} frames ({dur_s:.1f} s)"
        match_label = "Singles (1v1)" if analysis.match_type == "singles" else "Doubles (2v2)"
        meta_txt = (
            f"{match_label}   |   Court: 6.10 x 13.40 m (Far top / Near bottom)   |   "
            f"Clip: {dur_s:.1f} s ({total_frames} frames)"
        )

    cards: list[np.ndarray] = []
    cards.append(
        _render_court_panel(
            all_points,
            panel_w=270,
            panel_h=540,
            title="All Players",
            subtitle_top=f"Team Dist: {total_dist:.1f} m",
            subtitle_bot=all_sub_bot,
            accent_bgr=(56, 189, 248),
            sigma_m=sigma_m,
            draw_centroid=False,
            header_h=card_header_h,
        )
    )

    for slot in slot_order:
        img = thumbs.get(slot)
        title = _slot_card_title(slot, names, has_image=img is not None)
        st = stats.get(slot)
        if st:
            sub1 = f"Dist: {st['distance_m']:.1f} m"
            sub2 = f"Avg {st['avg_speed_mps']:.1f} | Max {st['max_speed_mps']:.1f} m/s"
        else:
            sub1 = "Dist: 0.0 m"
            sub2 = "No detections"
        cards.append(
            _render_court_panel(
                points_by_slot[slot],
                panel_w=270,
                panel_h=540,
                title=title,
                subtitle_top=sub1,
                subtitle_bot=sub2,
                accent_bgr=_SLOT_COLORS.get(slot, (200, 200, 200)),
                sigma_m=sigma_m,
                draw_centroid=True,
                player_image=img,
                header_h=card_header_h,
            )
        )

    outer_pad = 22
    gap = 16
    top_bar_h = 68
    card_h, card_w = cards[0].shape[:2]
    total_w = outer_pad * 2 + len(cards) * card_w + (len(cards) - 1) * gap
    total_h = outer_pad + top_bar_h + card_h + outer_pad

    dashboard = np.full((total_h, total_w, 3), (12, 16, 22), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        dashboard,
        "Goodminton Court Movement Heatmap",
        (outer_pad, outer_pad + 26),
        font,
        0.82,
        (242, 247, 252),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        dashboard,
        meta_txt,
        (outer_pad, outer_pad + 50),
        font,
        0.48,
        (158, 176, 192),
        1,
        cv2.LINE_AA,
    )

    _draw_colorbar(dashboard, total_w - outer_pad - 220, outer_pad + 22, bar_w=170, bar_h=14)

    y_cards = outer_pad + top_bar_h
    for idx, card in enumerate(cards):
        x0 = outer_pad + idx * (card_w + gap)
        dashboard[y_cards : y_cards + card_h, x0 : x0 + card_w] = card

    if not cv2.imwrite(str(out_path), dashboard):
        raise RuntimeError(f"Failed to write heatmap image to {out_path}")

    outputs: dict[str, Path] = {"combined": out_path}
    if split_players:
        stem = out_path.stem
        all_path = out_path.with_name(f"{stem}_all.png")
        all_panel = _render_court_panel(
            all_points,
            panel_w=420,
            panel_h=840,
            title="All Players",
            subtitle_top=f"Team Dist: {total_dist:.1f} m",
            subtitle_bot=all_sub_bot,
            accent_bgr=(56, 189, 248),
            sigma_m=sigma_m,
            draw_centroid=False,
            header_h=split_header_h,
        )
        cv2.imwrite(str(all_path), all_panel)
        outputs["all"] = all_path

        for slot in slot_order:
            slug = slot.lower().replace("-", "_")
            img = thumbs.get(slot)
            title = _slot_card_title(slot, names, has_image=img is not None)
            st = stats.get(slot)
            sub1 = f"Dist: {st['distance_m']:.1f} m" if st else "Dist: 0.0 m"
            sub2 = (
                f"Avg {st['avg_speed_mps']:.1f} | Max {st['max_speed_mps']:.1f} m/s"
                if st
                else "No detections"
            )
            slot_path = out_path.with_name(f"{stem}_{slug}.png")
            panel = _render_court_panel(
                points_by_slot[slot],
                panel_w=420,
                panel_h=840,
                title=title,
                subtitle_top=sub1,
                subtitle_bot=sub2,
                accent_bgr=_SLOT_COLORS.get(slot, (200, 200, 200)),
                sigma_m=sigma_m,
                draw_centroid=True,
                player_image=img,
                header_h=split_header_h,
            )
            cv2.imwrite(str(slot_path), panel)
            outputs[slot] = slot_path

    return outputs
