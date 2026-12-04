"""Shuttlecock trajectory outlier rejection, multi-hypothesis ballistic tracklets, within-shot smoothing, and short-gap interpolation."""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.signal import savgol_filter

from goodminton.core.types import FramePlayers, ShuttlePoint


def _clear_point(pt: ShuttlePoint) -> None:
    pt.visible = False
    pt.x = None
    pt.y = None
    pt.confidence = 0.0
    pt.interpolated = False
    pt.court_xy = None
    pt.height_m = None


def _point_in_player_body(
    pt: ShuttlePoint,
    players_by_frame: dict[int, list],
) -> bool:
    if pt.x is None or pt.y is None:
        return False
    px, py = float(pt.x), float(pt.y)
    for pl in players_by_frame.get(pt.frame_idx, ()):
        x1, y1, x2, y2 = pl.bbox_xyxy
        bh = max(1.0, float(y2) - float(y1))
        if pl.team == "near":
            if (x1 - 12.0) <= px <= (x2 + 12.0) and (y1 + 0.18 * bh) <= py <= (y2 + 12.0):
                return True
        else:
            if (x1 - 6.0) <= px <= (x2 + 6.0) and (y1 + 0.25 * bh) <= py <= (y2 + 6.0):
                return True
    return False


class _BallisticHypothesis:
    """2nd-order ballistic shuttle tracklet hypothesis for disambiguating interleaved distractions."""

    def __init__(self, idx: int, pt: ShuttlePoint) -> None:
        self.indices: list[int] = [idx]
        self.pts: list[ShuttlePoint] = [pt]

    def predict(self, frame_idx: int) -> tuple[np.ndarray, float]:
        p_last = np.array([float(self.pts[-1].x), float(self.pts[-1].y)], dtype=np.float64)  # type: ignore[arg-type]
        dt = max(1, frame_idx - self.pts[-1].frame_idx)
        if len(self.pts) == 1:
            return p_last, max(75.0, 65.0 * dt)

        p_prev = np.array([float(self.pts[-2].x), float(self.pts[-2].y)], dtype=np.float64)  # type: ignore[arg-type]
        dt1 = max(1, self.pts[-1].frame_idx - self.pts[-2].frame_idx)
        v = (p_last - p_prev) / dt1

        a = np.zeros(2, dtype=np.float64)
        if len(self.pts) >= 3:
            p_prev2 = np.array([float(self.pts[-3].x), float(self.pts[-3].y)], dtype=np.float64)  # type: ignore[arg-type]
            dt0 = max(1, self.pts[-2].frame_idx - self.pts[-3].frame_idx)
            v0 = (p_prev - p_prev2) / dt0
            a_raw = (v - v0) / max(1.0, 0.5 * (dt1 + dt0))
            an = float(np.linalg.norm(a_raw))
            if an > 14.0:
                a_raw = a_raw * (14.0 / an)
            a = a_raw

        pred = p_last + v * dt + 0.5 * a * (dt * dt)
        spd = float(np.linalg.norm(v))
        gate = min(95.0, 26.0 + 16.0 * dt + 0.22 * spd * dt)
        return pred, gate


def _passes_tracklet_quality(
    pts: list[ShuttlePoint],
    min_tracklet_span_px: float,
    players_by_frame: dict[int, list],
) -> bool:
    if len(pts) < 2:
        return False
    xs = [float(p.x) for p in pts]  # type: ignore[arg-type]
    ys = [float(p.y) for p in pts]  # type: ignore[arg-type]
    span = float(np.hypot(max(xs) - min(xs), max(ys) - min(ys)))
    max_conf = max(p.confidence for p in pts)

    if len(pts) == 2:
        if max_conf < 0.78 or span < min_tracklet_span_px:
            return False
    elif max_conf < 0.54 or span < min_tracklet_span_px:
        return False

    steps = [
        float(np.hypot(float(pts[j].x) - float(pts[j - 1].x), float(pts[j].y) - float(pts[j - 1].y)))  # type: ignore[arg-type]
        for j in range(1, len(pts))
    ]
    med_step = float(np.median(steps)) if steps else 0.0
    if len(pts) >= 4 and med_step < 2.5 and span < 45.0:
        return False

    if players_by_frame:
        bflags = [_point_in_player_body(p, players_by_frame) for p in pts]
        bfrac = sum(bflags) / len(pts)
        max_air = 0
        cur_air = 0
        for bf in bflags:
            if not bf:
                cur_air += 1
                max_air = max(max_air, cur_air)
            else:
                cur_air = 0
        if bfrac >= 0.65 and max_air < 3:
            return False

    return True


def _split_at_reversals(
    pts: list[ShuttlePoint], angle_thresh_deg: float = 58.0
) -> list[list[ShuttlePoint]]:
    """Split a continuous hypothesis at sharp racket-hit velocity reversals."""
    if len(pts) < 3:
        return [pts]
    shots: list[list[ShuttlePoint]] = [[pts[0]]]
    for i in range(1, len(pts) - 1):
        p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
        shots[-1].append(p1)
        dt1 = p1.frame_idx - p0.frame_idx
        dt2 = p2.frame_idx - p1.frame_idx
        if dt1 <= 3 and dt2 <= 3:
            v1 = np.array([float(p1.x) - float(p0.x), float(p1.y) - float(p0.y)], dtype=np.float64)  # type: ignore[arg-type]
            v2 = np.array([float(p2.x) - float(p1.x), float(p2.y) - float(p1.y)], dtype=np.float64)  # type: ignore[arg-type]
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n1 > 8.0 and n2 > 8.0:
                cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                if float(np.degrees(np.arccos(cos_a))) > angle_thresh_deg:
                    # Overlap hit apex cleanly so neither shot loses its endpoint
                    shots.append([p1])
    shots[-1].append(pts[-1])
    return [s for s in shots if len(s) >= 2]


def _drop_quadratic_outliers(pts: list[ShuttlePoint], max_resid_px: float = 22.0) -> list[ShuttlePoint]:
    """Reject single interior residual outliers inside a smooth flight shot using local deg-2 fits."""
    if len(pts) < 5:
        return pts

    fs = np.array([p.frame_idx for p in pts], dtype=np.float64)
    xs = np.array([float(p.x) for p in pts], dtype=np.float64)  # type: ignore[arg-type]
    ys = np.array([float(p.y) for p in pts], dtype=np.float64)  # type: ignore[arg-type]
    keep = np.ones(len(pts), dtype=bool)

    for i in range(1, len(pts) - 1):
        lo = max(0, i - 3)
        hi = min(len(pts), i + 4)
        nbrs = [j for j in range(lo, hi) if j != i and keep[j]]
        if len(nbrs) < 4:
            continue
        t_nbr = fs[nbrs] - fs[i]
        try:
            px = np.polyval(np.polyfit(t_nbr, xs[nbrs], 2), 0.0)
            py = np.polyval(np.polyfit(t_nbr, ys[nbrs], 2), 0.0)
        except Exception:
            continue
        if float(np.hypot(xs[i] - px, ys[i] - py)) > max_resid_px:
            keep[i] = False

    kept = [p for p, k in zip(pts, keep) if k]
    return kept if len(kept) >= 2 else pts


def clean_shuttle_track(
    points: list[ShuttlePoint],
    frame_players: list[FramePlayers] | None = None,
    min_conf: float = 0.42,
    static_radius_px: float = 4.5,
    static_min_frames: int = 5,
    global_static_cell_px: int = 4,
    global_static_min_hits: int = 6,
    max_jump_px: float = 180.0,
    tracklet_max_gap: int = 4,
    tracklet_max_step_px: float = 165.0,
    min_tracklet_span_px: float = 28.0,
    body_min_conf: float = 0.58,
    interp_max_gap: int = 3,
) -> list[ShuttlePoint]:
    """Clean shuttle FPs, separate ping-pong zig-zags via ballistic tracking, smooth shots, and bridge gaps."""
    del tracklet_max_step_px
    if not points:
        return []

    cleaned = [p.model_copy() for p in points]
    by_frame: dict[int, ShuttlePoint] = {p.frame_idx: p for p in cleaned}

    # 0. Strip stale interpolations and detections below confidence floor
    for pt in cleaned:
        if pt.interpolated or pt.confidence < min_conf:
            _clear_point(pt)

    # 1a. Local static suppression (e.g. ceiling lights / wall pinholes / court reflections)
    vis_indices = [
        i for i, p in enumerate(cleaned) if p.visible and p.x is not None and p.y is not None
    ]
    if len(vis_indices) >= static_min_frames:
        coords = np.array([[cleaned[i].x, cleaned[i].y] for i in vis_indices], dtype=np.float64)
        for k, idx in enumerate(vis_indices):
            lo = max(0, k - static_min_frames)
            hi = min(len(vis_indices), k + static_min_frames + 1)
            dists = np.linalg.norm(coords[lo:hi] - coords[k], axis=1)
            if int(np.sum(dists <= static_radius_px)) >= static_min_frames:
                _clear_point(cleaned[idx])

    # 1b. Global motionless-pinpoint hotspot suppression (intermittent lights / floor specks)
    vis_indices = [
        i for i, p in enumerate(cleaned) if p.visible and p.x is not None and p.y is not None
    ]
    if vis_indices and global_static_cell_px > 0:
        cell_px = float(global_static_cell_px)
        motionless_bins: Counter[tuple[int, int]] = Counter()
        min_steps: dict[int, float] = {}
        for k, idx in enumerate(vis_indices):
            cx, cy = float(cleaned[idx].x), float(cleaned[idx].y)  # type: ignore[arg-type]
            d_prev = (
                float(np.hypot(cx - float(cleaned[vis_indices[k - 1]].x), cy - float(cleaned[vis_indices[k - 1]].y)))  # type: ignore[arg-type]
                if k > 0 and (cleaned[idx].frame_idx - cleaned[vis_indices[k - 1]].frame_idx) <= 3
                else 999.0
            )
            d_next = (
                float(np.hypot(float(cleaned[vis_indices[k + 1]].x) - cx, float(cleaned[vis_indices[k + 1]].y) - cy))  # type: ignore[arg-type]
                if k + 1 < len(vis_indices) and (cleaned[vis_indices[k + 1]].frame_idx - cleaned[idx].frame_idx) <= 3
                else 999.0
            )
            ms = min(d_prev, d_next)
            min_steps[idx] = ms
            if ms < 1.8:
                motionless_bins[(int(cx // cell_px), int(cy // cell_px))] += 1

        hotspot_cells: set[tuple[int, int]] = set()
        for bx, by in motionless_bins:
            nbr_sum = sum(
                motionless_bins.get((bx + dx, by + dy), 0)
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
            )
            if nbr_sum >= global_static_min_hits:
                hotspot_cells.add((bx, by))

        if hotspot_cells:
            for idx in vis_indices:
                bx = int(float(cleaned[idx].x) // cell_px)  # type: ignore[arg-type]
                by = int(float(cleaned[idx].y) // cell_px)  # type: ignore[arg-type]
                near_hot = any(
                    (bx + dx, by + dy) in hotspot_cells
                    for dx in (-1, 0, 1)
                    for dy in (-1, 0, 1)
                )
                if near_hot and (min_steps[idx] < 4.0 or cleaned[idx].confidence < 0.60):
                    _clear_point(cleaned[idx])

    # 2. Remove isolated single-frame jump spikes relative to nearest visible neighbors
    vis_indices = [
        i for i, p in enumerate(cleaned) if p.visible and p.x is not None and p.y is not None
    ]
    to_drop: list[int] = []
    for k in range(1, len(vis_indices) - 1):
        i_prev, i_curr, i_next = vis_indices[k - 1], vis_indices[k], vis_indices[k + 1]
        dt1 = max(1, cleaned[i_curr].frame_idx - cleaned[i_prev].frame_idx)
        dt2 = max(1, cleaned[i_next].frame_idx - cleaned[i_curr].frame_idx)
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

    # 3. Player-body / racket-handle / shoe single-point gate
    players_by_frame: dict[int, list] = (
        {fp.frame_idx: fp.players for fp in frame_players} if frame_players else {}
    )
    if players_by_frame:
        vis_indices = [
            i for i, p in enumerate(cleaned) if p.visible and p.x is not None and p.y is not None
        ]
        body_map = {idx: _point_in_player_body(cleaned[idx], players_by_frame) for idx in vis_indices}
        for k, idx in enumerate(vis_indices):
            if body_map[idx] and cleaned[idx].confidence < body_min_conf:
                prev_air = (
                    k > 0
                    and (cleaned[idx].frame_idx - cleaned[vis_indices[k - 1]].frame_idx) <= 2
                    and not body_map[vis_indices[k - 1]]
                )
                next_air = (
                    k + 1 < len(vis_indices)
                    and (cleaned[vis_indices[k + 1]].frame_idx - cleaned[idx].frame_idx) <= 2
                    and not body_map[vis_indices[k + 1]]
                )
                if not (prev_air and next_air):
                    _clear_point(cleaned[idx])

    # 4. Multi-hypothesis ballistic tracklet builder + full-interval conflict resolution
    vis_indices = [
        i for i, p in enumerate(cleaned) if p.visible and p.x is not None and p.y is not None
    ]
    if not vis_indices:
        return cleaned

    max_hyp_gap = max(3, tracklet_max_gap)
    active: list[_BallisticHypothesis] = []
    finished: list[_BallisticHypothesis] = []

    for idx in vis_indices:
        pt = cleaned[idx]
        f_idx = pt.frame_idx
        still_active: list[_BallisticHypothesis] = []
        for hyp in active:
            if (f_idx - hyp.pts[-1].frame_idx) <= max_hyp_gap:
                still_active.append(hyp)
            else:
                finished.append(hyp)
        active = still_active

        pos = np.array([float(pt.x), float(pt.y)], dtype=np.float64)  # type: ignore[arg-type]
        best_hyp: _BallisticHypothesis | None = None
        best_err = 1e9
        for hyp in active:
            if hyp.pts[-1].frame_idx == f_idx:
                continue
            pred, gate = hyp.predict(f_idx)
            err = float(np.linalg.norm(pos - pred))
            if err <= gate and err < best_err:
                best_err = err
                best_hyp = hyp

        if best_hyp is not None:
            best_hyp.indices.append(idx)
            best_hyp.pts.append(pt)
        else:
            active.append(_BallisticHypothesis(idx, pt))
    finished.extend(active)

    valid_hyps = [
        h for h in finished if _passes_tracklet_quality(h.pts, min_tracklet_span_px, players_by_frame)
    ]
    valid_hyps.sort(
        key=lambda h: len(h.pts) * float(np.median([p.confidence for p in h.pts])),
        reverse=True,
    )

    claimed_frames: set[int] = set()
    kept_shots: list[list[ShuttlePoint]] = []
    for hyp in valid_hyps:
        unclaimed = [p for p in hyp.pts if p.frame_idx not in claimed_frames]
        if len(unclaimed) < 2:
            continue
        subs: list[list[ShuttlePoint]] = [[unclaimed[0]]]
        for p in unclaimed[1:]:
            if (p.frame_idx - subs[-1][-1].frame_idx) <= max_hyp_gap:
                subs[-1].append(p)
            else:
                subs.append([p])

        for sub in subs:
            if _passes_tracklet_quality(sub, min_tracklet_span_px, players_by_frame):
                for ff in range(sub[0].frame_idx, sub[-1].frame_idx + 1):
                    claimed_frames.add(ff)
                kept_shots.extend(_split_at_reversals(sub))

    kept_shots.sort(key=lambda s: s[0].frame_idx)
    kept_shots = [[p.model_copy() for p in shot] for shot in kept_shots]

    # Clear all points first, then populate within-shot smoothed + quadratically bridged detections
    for pt in cleaned:
        _clear_point(pt)

    # 5. Within-shot quadratic outlier rejection, Savitzky-Golay smoothing & ballistic gap interpolation
    for shot in kept_shots:
        shot_clean = _drop_quadratic_outliers(shot, max_resid_px=22.0)
        if len(shot_clean) < 2:
            continue

        fs = np.array([p.frame_idx for p in shot_clean], dtype=np.float64)
        xs = np.array([float(p.x) for p in shot_clean], dtype=np.float64)  # type: ignore[arg-type]
        ys = np.array([float(p.y) for p in shot_clean], dtype=np.float64)  # type: ignore[arg-type]
        cs = np.array([p.confidence for p in shot_clean], dtype=np.float64)

        if len(shot_clean) >= 5:
            win = min(7, len(shot_clean) if len(shot_clean) % 2 == 1 else len(shot_clean) - 1)
            if win >= 5:
                xs = savgol_filter(xs, window_length=win, polyorder=2)
                ys = savgol_filter(ys, window_length=win, polyorder=2)

        for i in range(len(shot_clean)):
            f_i = int(fs[i])
            dst = by_frame.get(f_i)
            if dst is not None:
                dst.x = round(float(xs[i]), 2)
                dst.y = round(float(ys[i]), 2)
                dst.confidence = round(float(cs[i]), 4)
                dst.visible = True
                dst.interpolated = False

            if i + 1 < len(shot_clean):
                gap = int(fs[i + 1] - fs[i]) - 1
                if 1 <= gap <= interp_max_gap:
                    if min(cs[i], cs[i + 1]) < 0.45:
                        continue
                    dist = float(np.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i]))
                    if dist > 150.0 * (gap + 1):
                        continue
                    lo = max(0, i - 2)
                    hi = min(len(shot_clean), i + 4)
                    deg = 2 if (hi - lo) >= 3 else 1
                    t_loc = fs[lo:hi] - fs[i]
                    px_poly = np.poly1d(np.polyfit(t_loc, xs[lo:hi], deg))
                    py_poly = np.poly1d(np.polyfit(t_loc, ys[lo:hi], deg))
                    fill_conf = round(float(0.75 * min(cs[i], cs[i + 1])), 4)
                    for step in range(1, gap + 1):
                        f_mid = f_i + step
                        dst_mid = by_frame.get(f_mid)
                        if dst_mid is not None and not dst_mid.visible:
                            dst_mid.x = round(float(px_poly(step)), 2)
                            dst_mid.y = round(float(py_poly(step)), 2)
                            dst_mid.confidence = fill_conf
                            dst_mid.visible = True
                            dst_mid.interpolated = True

    return cleaned
