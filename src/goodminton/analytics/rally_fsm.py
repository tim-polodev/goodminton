"""Rally segmentation Finite-State Machine (FSM)."""

from __future__ import annotations

import numpy as np

from goodminton.core.types import (
    CalibrationData,
    FramePlayers,
    HitEvent,
    RallySegment,
    ShotMetrics,
    ShuttlePoint,
    TeamSide,
)
from goodminton.physics.speed_3d import estimate_shot_speed_3d


def _infer_serving_side(
    rally_hits: list[HitEvent],
    frame_players: list[FramePlayers],
    start_frame: int,
) -> TeamSide | None:
    if rally_hits and rally_hits[0].hitter_side is not None:
        return rally_hits[0].hitter_side
    # Fallback: check which side has a player positioned inside the service box near start_frame
    for fp in frame_players:
        if abs(fp.frame_idx - start_frame) <= 5:
            near_srv = [p for p in fp.players if p.team == "near" and 0.76 <= p.court_xy[1] <= 4.72]
            far_srv = [p for p in fp.players if p.team == "far" and 8.68 <= p.court_xy[1] <= 12.64]
            if len(near_srv) > len(far_srv):
                return "near"
            if len(far_srv) > len(near_srv):
                return "far"
    return None


def segment_rallies(
    shuttle_track: list[ShuttlePoint],
    hits: list[HitEvent],
    frame_players: list[FramePlayers],
    calibration: CalibrationData,
    min_duration_s: float = 1.2,
    min_hits: int = 2,
    gap_end_s: float = 2.2,
    v_terminal: float = 6.7,
) -> list[RallySegment]:
    """Segment continuous play into badminton rallies and compute per-shot 3D speeds."""
    if not hits:
        return []

    # Group hits into candidate rallies based on inter-hit gaps and active shuttle flight
    vis_times = np.array(
        [sp.timestamp_s for sp in shuttle_track if sp.visible], dtype=np.float64
    )

    groups: list[list[HitEvent]] = [[hits[0]]]
    for h in hits[1:]:
        prev_h = groups[-1][-1]
        gap = h.timestamp_s - prev_h.timestamp_s
        # Check shuttle visibility ratio inside the gap
        if gap <= gap_end_s:
            groups[-1].append(h)
        elif gap <= gap_end_s * 1.45 and vis_times.size > 0:
            in_gap = int(np.sum((vis_times > prev_h.timestamp_s) & (vis_times < h.timestamp_s)))
            expected = max(1.0, gap * 15.0)
            if in_gap / expected >= 0.45:
                groups[-1].append(h)
            else:
                groups.append([h])
        else:
            groups.append([h])

    rallies: list[RallySegment] = []
    global_shot_idx = 0

    for grp in groups:
        t_start = grp[0].timestamp_s
        # Extend rally end slightly after last hit while shuttle remains actively visible
        last_hit = grp[-1]
        t_end = last_hit.timestamp_s + 0.55
        end_frame = last_hit.frame_idx + 16
        for sp in shuttle_track:
            if last_hit.timestamp_s < sp.timestamp_s <= last_hit.timestamp_s + 1.8:
                if sp.visible:
                    t_end = max(t_end, sp.timestamp_s)
                    end_frame = max(end_frame, sp.frame_idx)

        duration = t_end - t_start
        if len(grp) < min_hits and duration < min_duration_s:
            continue
        if len(grp) < 1:
            continue

        rally_idx = len(rallies)
        rally_shuttle = [
            sp for sp in shuttle_track if (t_start - 0.1) <= sp.timestamp_s <= (t_end + 0.1)
        ]

        shots: list[ShotMetrics] = []
        for hi in range(len(grp)):
            h0 = grp[hi]
            h1 = grp[hi + 1] if hi + 1 < len(grp) else None
            seg_pts = [
                sp
                for sp in rally_shuttle
                if (h0.timestamp_s - 0.03) <= sp.timestamp_s <= ((h1.timestamp_s if h1 else t_end) + 0.03)
            ]
            shot = estimate_shot_speed_3d(
                shot_idx=global_shot_idx,
                rally_idx=rally_idx,
                hit_start=h0,
                hit_end=h1,
                shuttle_points=seg_pts,
                calibration=calibration,
                v_terminal=v_terminal,
            )
            shots.append(shot)
            global_shot_idx += 1

        launch_speeds = [s.launch_speed_kmh for s in shots if s.launch_speed_kmh is not None]
        avg_speeds = [s.avg_speed_kmh for s in shots if s.avg_speed_kmh is not None]
        serving_side = _infer_serving_side(grp, frame_players, grp[0].frame_idx)

        rallies.append(
            RallySegment(
                rally_idx=rally_idx,
                start_frame=grp[0].frame_idx,
                end_frame=end_frame,
                start_s=round(t_start, 4),
                end_s=round(t_end, 4),
                duration_s=round(duration, 3),
                shot_count=len(shots),
                serving_side=serving_side,
                max_speed_kmh=round(max(launch_speeds), 1) if launch_speeds else None,
                avg_speed_kmh=round(float(np.mean(avg_speeds)), 1) if avg_speeds else None,
                shots=shots,
            )
        )

    return rallies
