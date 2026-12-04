"""Shuttlecock trajectory outlier rejection, tracklet filtering, and short-gap interpolation."""

from __future__ import annotations

import numpy as np

from goodminton.core.types import ShuttlePoint


def _clear_point(pt: ShuttlePoint) -> None:
    pt.visible = False
    pt.x = None
    pt.y = None
    pt.confidence = 0.0
    pt.interpolated = False


def clean_shuttle_track(
    points: list[ShuttlePoint],
    static_radius_px: float = 7.0,
    static_min_frames: int = 8,
    max_jump_px: float = 220.0,
    tracklet_max_gap: int = 3,
    tracklet_max_step_px: float = 190.0,
    interp_max_gap: int = 4,
) -> list[ShuttlePoint]:
    """Remove static false positives, isolated noise tracklets, single-frame spikes, and bridge short gaps."""
    if not points:
        return []

    cleaned = [p.model_copy() for p in points]

    # 1. Suppress static detections (e.g. ceiling lights / court tape reflections)
    vis_indices = [i for i, p in enumerate(cleaned) if p.visible and p.x is not None and p.y is not None]
    if len(vis_indices) >= static_min_frames:
        coords = np.array([[cleaned[i].x, cleaned[i].y] for i in vis_indices], dtype=np.float64)
        for k, idx in enumerate(vis_indices):
            lo = max(0, k - static_min_frames)
            hi = min(len(vis_indices), k + static_min_frames + 1)
            dists = np.linalg.norm(coords[lo:hi] - coords[k], axis=1)
            if int(np.sum(dists <= static_radius_px)) >= static_min_frames:
                _clear_point(cleaned[idx])

    # 2. Remove isolated jump spikes relative to nearest visible neighbors
    vis_indices = [i for i, p in enumerate(cleaned) if p.visible and p.x is not None and p.y is not None]
    to_drop: list[int] = []
    for k in range(1, len(vis_indices) - 1):
        i_prev, i_curr, i_next = vis_indices[k - 1], vis_indices[k], vis_indices[k + 1]
        dt1 = max(1, i_curr - i_prev)
        dt2 = max(1, i_next - i_curr)
        p_prev = np.array([cleaned[i_prev].x, cleaned[i_prev].y], dtype=np.float64)
        p_curr = np.array([cleaned[i_curr].x, cleaned[i_curr].y], dtype=np.float64)
        p_next = np.array([cleaned[i_next].x, cleaned[i_next].y], dtype=np.float64)

        d1 = float(np.linalg.norm(p_curr - p_prev))
        d2 = float(np.linalg.norm(p_next - p_curr))
        d_bridge = float(np.linalg.norm(p_next - p_prev))

        if d1 > max_jump_px * dt1 and d2 > max_jump_px * dt2 and d_bridge < max_jump_px * (dt1 + dt2):
            to_drop.append(i_curr)
    for idx in to_drop:
        _clear_point(cleaned[idx])

    # 3. Connected-tracklet orphan filter (drops 1-frame flickers and weak 2-frame noise bursts)
    vis_indices = [i for i, p in enumerate(cleaned) if p.visible and p.x is not None and p.y is not None]
    if vis_indices:
        tracklets: list[list[int]] = [[vis_indices[0]]]
        for idx in vis_indices[1:]:
            prev_idx = tracklets[-1][-1]
            dt = idx - prev_idx
            step = float(
                np.hypot(
                    float(cleaned[idx].x) - float(cleaned[prev_idx].x),  # type: ignore[arg-type]
                    float(cleaned[idx].y) - float(cleaned[prev_idx].y),  # type: ignore[arg-type]
                )
            )
            if dt <= tracklet_max_gap and step <= tracklet_max_step_px * dt:
                tracklets[-1].append(idx)
            else:
                tracklets.append([idx])

        for trk in tracklets:
            if len(trk) == 1:
                _clear_point(cleaned[trk[0]])
            elif len(trk) == 2:
                max_conf = max(cleaned[i].confidence for i in trk)
                if max_conf < 0.72:
                    for i in trk:
                        _clear_point(cleaned[i])

    # 4. Linear interpolation across short gaps <= interp_max_gap
    vis_indices = [i for i, p in enumerate(cleaned) if p.visible and p.x is not None and p.y is not None]
    for k in range(len(vis_indices) - 1):
        i0, i1 = vis_indices[k], vis_indices[k + 1]
        gap = i1 - i0 - 1
        if 1 <= gap <= interp_max_gap:
            x0, y0 = float(cleaned[i0].x), float(cleaned[i0].y)  # type: ignore[arg-type]
            x1, y1 = float(cleaned[i1].x), float(cleaned[i1].y)  # type: ignore[arg-type]
            if np.hypot(x1 - x0, y1 - y0) > 180.0 * (gap + 1):
                continue
            for step in range(1, gap + 1):
                alpha = step / (gap + 1)
                idx = i0 + step
                cleaned[idx].x = round(x0 + alpha * (x1 - x0), 2)
                cleaned[idx].y = round(y0 + alpha * (y1 - y0), 2)
                cleaned[idx].visible = True
                cleaned[idx].interpolated = True
                cleaned[idx].confidence = round(
                    0.5 * min(cleaned[i0].confidence, cleaned[i1].confidence), 4
                )

    return cleaned
