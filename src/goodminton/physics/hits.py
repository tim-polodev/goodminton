"""Audio-visual racket hit detection fusing shuttle trajectory, pose, and audio."""

from __future__ import annotations

import numpy as np

from goodminton.calibration.geometry import pixel_to_height_at_xy
from goodminton.core.types import (
    AudioHit,
    CalibrationData,
    FramePlayers,
    HitEvent,
    PlayerDetection,
    ShuttlePoint,
)


def _point_to_bbox_dist(px: float, py: float, bbox: tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = bbox
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return float(np.hypot(dx, dy))


def _nearest_player(
    px: float, py: float, players: list[PlayerDetection]
) -> tuple[PlayerDetection | None, float]:
    best_p: PlayerDetection | None = None
    best_d = float("inf")
    for p in players:
        d = _point_to_bbox_dist(px, py, p.bbox_xyxy)
        # Prefer wrist proximity when wrists are visible
        if len(p.keypoints_xyc) >= 11:
            for idx in (9, 10):
                wu, wv, wc = p.keypoints_xyc[idx]
                if wc > 0.25:
                    d = min(d, float(np.hypot(px - wu, py - wv)) * 0.85)
        if d < best_d:
            best_d = d
            best_p = p
    return best_p, best_d


def _estimate_hit_3d(
    player: PlayerDetection | None,
    shuttle_pt: ShuttlePoint | None,
    calibration: CalibrationData,
) -> tuple[float, float, float] | None:
    if player is None:
        return None
    cx, cy = player.court_xy
    z = player.wrist_height_m if player.wrist_height_m is not None else 1.55
    if shuttle_pt is not None and shuttle_pt.visible and shuttle_pt.x is not None and shuttle_pt.y is not None:
        z_ray = pixel_to_height_at_xy(calibration, shuttle_pt.x, shuttle_pt.y, cx, cy)
        if z_ray is not None and 0.2 <= z_ray <= 3.6:
            z = 0.65 * z_ray + 0.35 * z
    return (round(float(cx), 3), round(float(cy), 3), round(float(z), 3))


def detect_hits(
    shuttle_track: list[ShuttlePoint],
    frame_players: list[FramePlayers],
    audio_hits: list[AudioHit],
    calibration: CalibrationData,
    audio_window_s: float = 0.14,
    dedup_window_s: float = 0.25,
) -> list[HitEvent]:
    """Detect racket-hit events by fusing trajectory inflections, player proximity, and audio."""
    if not shuttle_track and not audio_hits:
        return []

    players_by_frame: dict[int, list[PlayerDetection]] = {
        fp.frame_idx: fp.players for fp in frame_players
    }
    shuttle_by_frame: dict[int, ShuttlePoint] = {
        sp.frame_idx: sp for sp in shuttle_track
    }
    times_arr = np.array([sp.timestamp_s for sp in shuttle_track], dtype=np.float64)
    frames_arr = np.array([sp.frame_idx for sp in shuttle_track], dtype=np.int64)

    candidates: list[dict] = []

    # 1. Trajectory velocity reversals & start-of-flight detections
    vis = [sp for sp in shuttle_track if sp.visible and sp.x is not None and sp.y is not None]
    for k in range(1, len(vis) - 1):
        p_prev, p_curr, p_next = vis[k - 1], vis[k], vis[k + 1]
        dt1 = max(1e-3, p_curr.timestamp_s - p_prev.timestamp_s)
        dt2 = max(1e-3, p_next.timestamp_s - p_curr.timestamp_s)
        if dt1 > 0.35 or dt2 > 0.35:
            continue

        v1 = np.array([(p_curr.x - p_prev.x) / dt1, (p_curr.y - p_prev.y) / dt1])
        v2 = np.array([(p_next.x - p_curr.x) / dt2, (p_next.y - p_curr.y) / dt2])
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 15.0 and n2 < 15.0:
            continue

        cos_ang = float(np.dot(v1, v2) / (n1 * n2 + 1e-9))
        cos_ang = max(-1.0, min(1.0, cos_ang))
        angle_deg = float(np.degrees(np.arccos(cos_ang)))
        vy_flip = (v1[1] * v2[1] < 0) and (abs(v2[1] - v1[1]) > 140.0)

        if angle_deg > 34.0 or vy_flip:
            plist = players_by_frame.get(p_curr.frame_idx, [])
            hitter, dist_px = _nearest_player(float(p_curr.x), float(p_curr.y), plist)
            prox_bonus = 0.35 if dist_px < 95.0 else (0.15 if dist_px < 170.0 else 0.0)
            conf = min(1.0, 0.35 + (angle_deg / 180.0) * 0.4 + prox_bonus)
            candidates.append(
                {
                    "frame_idx": p_curr.frame_idx,
                    "timestamp_s": p_curr.timestamp_s,
                    "hitter": hitter,
                    "shuttle_pt": p_curr,
                    "audio_matched": False,
                    "audio_strength": 0.0,
                    "conf": conf,
                }
            )

    # 2. Match audio hits to visual candidates or nearest shuttle/player moment
    for ah in audio_hits:
        matched_cand = None
        best_dt = audio_window_s
        for c in candidates:
            dt = abs(c["timestamp_s"] - ah.timestamp_s)
            if dt <= best_dt:
                best_dt = dt
                matched_cand = c

        if matched_cand is not None:
            matched_cand["audio_matched"] = True
            matched_cand["audio_strength"] = max(matched_cand["audio_strength"], ah.strength)
            matched_cand["conf"] = min(1.0, matched_cand["conf"] + 0.35)
        elif times_arr.size > 0:
            idx = int(np.argmin(np.abs(times_arr - ah.timestamp_s)))
            f_idx = int(frames_arr[idx])
            ts = float(times_arr[idx])
            # Look +/- 2 frames for nearest visible shuttle point
            sp_best = None
            hitter_best = None
            best_d = 140.0
            for df in (0, -1, 1, -2, 2):
                sp = shuttle_by_frame.get(f_idx + df)
                if sp is not None and sp.visible and sp.x is not None and sp.y is not None:
                    plist = players_by_frame.get(f_idx + df, [])
                    hitter, d = _nearest_player(sp.x, sp.y, plist)
                    if hitter is not None and d < best_d:
                        best_d = d
                        sp_best = sp
                        hitter_best = hitter
            if sp_best is not None and hitter_best is not None:
                candidates.append(
                    {
                        "frame_idx": sp_best.frame_idx,
                        "timestamp_s": ah.timestamp_s,
                        "hitter": hitter_best,
                        "shuttle_pt": sp_best,
                        "audio_matched": True,
                        "audio_strength": ah.strength,
                        "conf": min(0.9, 0.45 + 0.05 * min(ah.snr, 8.0)),
                    }
                )

    # 3. Sort chronologically and deduplicate within dedup_window_s
    candidates.sort(key=lambda c: c["timestamp_s"])
    deduped: list[dict] = []
    for c in candidates:
        if deduped and (c["timestamp_s"] - deduped[-1]["timestamp_s"]) < dedup_window_s:
            if c["conf"] > deduped[-1]["conf"]:
                deduped[-1] = c
        else:
            deduped.append(c)

    # Keep reliable hits (either audio matched or strong visual + player proximity)
    events: list[HitEvent] = []
    for c in deduped:
        if not c["audio_matched"] and c["conf"] < 0.62:
            continue
        hitter: PlayerDetection | None = c["hitter"]
        sp: ShuttlePoint | None = c["shuttle_pt"]
        pos3d = _estimate_hit_3d(hitter, sp, calibration)
        events.append(
            HitEvent(
                hit_idx=len(events),
                frame_idx=int(c["frame_idx"]),
                timestamp_s=round(float(c["timestamp_s"]), 4),
                hitter_side=hitter.team if hitter else None,
                hitter_slot=hitter.slot_label if hitter else None,
                shuttle_xy=(sp.x, sp.y) if sp and sp.x is not None and sp.y is not None else None,
                hit_pos_3d=pos3d,
                audio_matched=bool(c["audio_matched"]),
                audio_strength=round(float(c["audio_strength"]), 5),
                confidence=round(float(c["conf"]), 3),
            )
        )
    return events
