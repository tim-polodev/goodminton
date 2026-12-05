"""3D aerodynamic shuttlecock trajectory reconstruction for accurate minimap display."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from goodminton.calibration.court_model import COURT_LENGTH_M, COURT_WIDTH_M, NET_Y_M
from goodminton.calibration.geometry import (
    pixel_to_court_xy,
    pixel_to_ray_3d,
    project_3d_to_pixel,
)
from goodminton.core.types import CalibrationData, FramePlayers, PlayerDetection, ShuttlePoint
from goodminton.physics.speed_3d import GRAVITY_MPS2, simulate_shuttle_3d

_SIDES: tuple[str, str] = ("near", "far")
_HYPOTHESES: tuple[tuple[str, str], ...] = (
    ("near", "far"),
    ("far", "near"),
    ("near", "near"),
    ("far", "far"),
)

# Anchor tuple: (x, y, z, dxy_m, norm2d, is_player)
SideAnchor = tuple[float, float, float, float, float, bool]
# Fitted hypothesis: (score, rms_px, pts3d, s0, s1)
ShotHypothesis = tuple[float, float, np.ndarray, str, str]


def _poly2d_rms(ts: np.ndarray, uv: np.ndarray) -> float:
    """Compute 2D pixel RMS residual of a polynomial curve fit (cubic when >= 8 pts)."""
    n = len(ts)
    if n <= 3:
        return 0.0
    t_rel = ts - ts[0]
    span = max(float(t_rel[-1]), 1e-3)
    t_norm = t_rel / span
    deg = min(3 if n >= 8 else 2, n - 1)
    px = np.polyval(np.polyfit(t_norm, uv[:, 0], deg), t_norm)
    py = np.polyval(np.polyfit(t_norm, uv[:, 1], deg), t_norm)
    return float(np.sqrt(np.mean((px - uv[:, 0]) ** 2 + (py - uv[:, 1]) ** 2)))


def _split_short_run(run: list[ShuttlePoint]) -> list[list[ShuttlePoint]]:
    """Preserve 1-frame sharp reversal splitting on runs shorter than 5 frames."""
    out: list[list[ShuttlePoint]] = [[run[0]]]
    for curr in run[1:]:
        if len(out[-1]) >= 2:
            p0, prev = out[-1][-2], out[-1][-1]
            v1 = np.array([float(prev.x) - float(p0.x), float(prev.y) - float(p0.y)], dtype=np.float64)  # type: ignore[arg-type]
            v2 = np.array([float(curr.x) - float(prev.x), float(curr.y) - float(prev.y)], dtype=np.float64)  # type: ignore[arg-type]
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n1 > 8.0 and n2 > 8.0:
                cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                ang = float(np.degrees(np.arccos(cos_a)))
                is_smooth_apex = (
                    v1[1] < -5.0 and v2[1] > 5.0 and float(v1[0] * v2[0]) >= -20.0
                )
                if ang > 58.0 and not is_smooth_apex:
                    out.append([curr])
                    continue
        out[-1].append(curr)
    return out


def _refine_corner_idx(
    uv: np.ndarray, lo: int, hi: int, mode: str
) -> int:
    """Locate the exact impact frame inside `[lo + 1 .. hi - 1]`."""
    a = max(0, lo)
    b = min(len(uv) - 1, hi)
    if b - a <= 2:
        return (a + b) // 2
    if mode == "ymax":
        return int(a + 1 + np.argmax(uv[a + 1 : b, 1]))
    chord = uv[b] - uv[a]
    chord_len = float(np.linalg.norm(chord))
    if chord_len < 1e-6:
        return (a + b) // 2
    vecs = uv[a + 1 : b] - uv[a]
    # 2D cross product magnitude gives perpendicular distance to the chord
    dists = np.abs(chord[0] * vecs[:, 1] - chord[1] * vecs[:, 0]) / chord_len
    return int(a + 1 + np.argmax(dists))


def _merge_ballistic_fragments(shots: list[list[ShuttlePoint]]) -> list[list[ShuttlePoint]]:
    """Merge high-clear ascending/descending fragments separated by short ceiling/glare gaps."""
    merged: list[list[ShuttlePoint]] = []
    for sh in shots:
        if not merged or len(merged[-1]) < 3 or len(sh) < 3:
            merged.append(sh)
            continue
        prev = merged[-1]
        gap = sh[0].frame_idx - prev[-1].frame_idx
        if 3 < gap <= 14:
            dt_prev = max(1, prev[-1].frame_idx - prev[-3].frame_idx)
            dt_curr = max(1, sh[2].frame_idx - sh[0].frame_idx)
            vy_end = (float(prev[-1].y) - float(prev[-3].y)) / dt_prev  # type: ignore[arg-type]
            vy_st = (float(sh[2].y) - float(sh[0].y)) / dt_curr  # type: ignore[arg-type]
            dx_gap = abs(float(sh[0].x) - float(prev[-1].x))  # type: ignore[arg-type]
            dy_gap = abs(float(sh[0].y) - float(prev[-1].y))  # type: ignore[arg-type]
            if vy_end <= 6.0 and vy_st >= -6.0 and dx_gap <= 120.0 and dy_gap <= 120.0:
                comb = prev + sh
                ts = np.array([sp.timestamp_s for sp in comb], dtype=np.float64)
                uv = np.array([[float(sp.x), float(sp.y)] for sp in comb], dtype=np.float64)  # type: ignore[arg-type]
                if _poly2d_rms(ts, uv) < 16.0:
                    # Ensure predicted midpoint is at or above chord (+y is down -> not a bounce)
                    t_rel = (ts - ts[0]) / max(float(ts[-1] - ts[0]), 1e-3)
                    t_mid = 0.5 * (t_rel[len(prev) - 1] + t_rel[len(prev)])
                    deg = min(3 if len(comb) >= 8 else 2, len(comb) - 1)
                    y_pred_mid = float(np.polyval(np.polyfit(t_rel, uv[:, 1], deg), t_mid))
                    y_chord_mid = 0.5 * (float(prev[-1].y) + float(sh[0].y))  # type: ignore[arg-type]
                    if y_pred_mid <= y_chord_mid + 15.0:
                        merged[-1] = comb
                        continue
        merged.append(sh)
    return merged


def segment_shuttle_shots(points: list[ShuttlePoint]) -> list[list[ShuttlePoint]]:
    """Split visible shuttle observations into individual flight shots at gaps, jumps, or hit reversals."""
    vis = [p for p in points if p.visible and p.x is not None and p.y is not None]
    if not vis:
        return []

    raw_runs: list[list[ShuttlePoint]] = [[vis[0]]]
    for curr in vis[1:]:
        prev = raw_runs[-1][-1]
        dt = curr.frame_idx - prev.frame_idx
        step = float(np.hypot(float(curr.x) - float(prev.x), float(curr.y) - float(prev.y)))  # type: ignore[arg-type]
        if dt > 3 or step > 150.0 * max(1, dt):
            raw_runs.append([curr])
        else:
            raw_runs[-1].append(curr)

    shots: list[list[ShuttlePoint]] = []
    for run in raw_runs:
        if len(run) < 5:
            shots.extend(_split_short_run(run))
            continue

        uv = np.array([[float(p.x), float(p.y)] for p in run], dtype=np.float64)  # type: ignore[arg-type]
        ts = np.array([p.timestamp_s for p in run], dtype=np.float64)
        splits = [0]
        i = 2
        while i < len(run) - 2:
            k = min(3, i - splits[-1], len(run) - 1 - i)
            if k < 2:
                i += 1
                continue
            v_pre = uv[i] - uv[i - k]
            v_post = uv[i + k] - uv[i]
            n1, n2 = float(np.linalg.norm(v_pre)), float(np.linalg.norm(v_post))

            hit_mode: str | None = None
            if v_pre[1] > 10.0 and v_post[1] < -10.0:
                hit_mode = "ymax"
            elif n1 > 10.0 and n2 > 10.0:
                cos_a = float(np.clip(np.dot(v_pre, v_post) / (n1 * n2), -1.0, 1.0))
                ang = float(np.degrees(np.arccos(cos_a)))
                is_smooth_apex = (
                    v_pre[1] < -5.0 and v_post[1] > 5.0 and float(v_pre[0] * v_post[0]) >= -20.0
                )
                if ang > 55.0 and not is_smooth_apex:
                    hit_mode = "chord"
                else:
                    s_pre = n1 / max(1e-3, float(ts[i] - ts[i - k]))
                    s_post = n2 / max(1e-3, float(ts[i + k] - ts[i]))
                    if s_post > 2.3 * max(s_pre, 80.0) and s_post > 450.0 and ang > 18.0:
                        hit_mode = "chord"

            if hit_mode is not None:
                best_j = _refine_corner_idx(
                    uv, max(splits[-1], i - k), min(len(run) - 1, i + k), hit_mode
                )
                if best_j - splits[-1] >= 3 and len(run) - best_j >= 3:
                    splits.append(best_j)
                    i = best_j + 3
                    continue
            i += 1

        splits.append(len(run))
        for a, b in zip(splits[:-1], splits[1:]):
            shots.append(run[a:b])

    return _merge_ballistic_fragments(shots)


def _find_side_anchor(
    cal: CalibrationData,
    u: float,
    v: float,
    f_idx: int,
    players_by_frame: dict[int, list[PlayerDetection]],
    side: str,
) -> SideAnchor | None:
    """Return best 3D endpoint anchor `(x, y, z, dxy, norm2d, is_player)` on `side` ('near' or 'far')."""
    o, d = pixel_to_ray_3d(cal, u, v)
    denom = float(d[0] * d[0] + d[1] * d[1])
    if denom < 1e-9:
        return None

    best: SideAnchor | None = None
    best_score = 1e9
    for df in (0, -1, 1, -2, 2, -3, 3):
        pls = players_by_frame.get(f_idx + df)
        if not pls:
            continue
        for pl in pls:
            if pl.team != side:
                continue
            px, py = float(pl.court_xy[0]), float(pl.court_xy[1])
            s = ((px - float(o[0])) * float(d[0]) + (py - float(o[1])) * float(d[1])) / denom
            if s <= 0.1:
                continue
            rx, ry, rz = o + s * d
            dxy = float(np.hypot(float(rx) - px, float(ry) - py))
            x0, y0, x1, y1 = pl.bbox_xyxy
            bw = max(10.0, float(x1 - x0))
            bh = max(10.0, float(y1 - y0))
            # Scale-normalized 2D expanded-bbox distance (allows overhead racket reach 0.75*bh)
            dx2 = max(float(x0) - 0.35 * bw - u, 0.0, u - (float(x1) + 0.35 * bw))
            dy2 = max(float(y0) - 0.75 * bh - v, 0.0, v - float(y1))
            norm2d = float(np.hypot(dx2, dy2)) / bh
            if dxy < 2.2 and -0.2 <= float(rz) <= 3.6:
                sc = dxy + 0.6 * norm2d
                if sc < best_score:
                    best_score = sc
                    best = (px, py, float(np.clip(rz, 0.25, 3.1)), dxy, norm2d, True)
        if best is not None:
            break

    if best is not None:
        return best

    # Floor fallback restricted strictly to the requested side
    fxy = pixel_to_court_xy(cal, u, v, z=0.15)
    if fxy is not None:
        fx, fy = float(fxy[0]), float(fxy[1])
        on_side = (fy < NET_Y_M + 0.5) if side == "near" else (fy > NET_Y_M - 0.5)
        if (
            on_side
            and -1.5 <= fx <= COURT_WIDTH_M + 1.5
            and -1.5 <= fy <= COURT_LENGTH_M + 1.5
        ):
            return (fx, fy, 0.15, 1.8, 1.5, False)

    # Fallback: ray intersect typical player/receiving depth on requested side
    target_y = 3.0 if side == "near" else 10.4
    if abs(float(d[1])) > 1e-6:
        s = (target_y - float(o[1])) / float(d[1])
        if s > 0.1:
            pt = o + s * d
            if -2.0 <= float(pt[0]) <= COURT_WIDTH_M + 2.0 and 0.0 <= float(pt[2]) <= 5.5:
                return (
                    float(pt[0]),
                    float(pt[1]),
                    float(np.clip(float(pt[2]), 0.2, 4.5)),
                    2.5,
                    2.0,
                    False,
                )
    return None


def _find_player_anchor(
    cal: CalibrationData,
    u: float,
    v: float,
    f_idx: int,
    players_by_frame: dict[int, list[PlayerDetection]],
) -> tuple[float, float, float, str] | None:
    """Compatibility helper picking closest cylinder match across both sides."""
    best: tuple[float, float, float, str] | None = None
    best_dist = 1.65
    for side in _SIDES:
        cand = _find_side_anchor(cal, u, v, f_idx, players_by_frame, side)
        if cand is not None and cand[5] and cand[3] < best_dist:
            best_dist = cand[3]
            best = (cand[0], cand[1], cand[2], side)
    return best


def _ray_intersect_y(
    cal: CalibrationData, u: float, v: float, target_y: float
) -> tuple[float, float, float] | None:
    """Intersect camera ray from `(u, v)` with vertical plane `Y = target_y`."""
    o, d = pixel_to_ray_3d(cal, u, v)
    if abs(float(d[1])) < 1e-6:
        return None
    s = (target_y - float(o[1])) / float(d[1])
    if s <= 0.1:
        return None
    pt = o + s * d
    return float(pt[0]), float(pt[1]), float(pt[2])


def _net_crossing_z(pts3d: np.ndarray) -> float | None:
    """Return linearly interpolated height Z where `pts3d` crosses `Y = NET_Y_M`, or None."""
    ys = pts3d[:, 1]
    for i in range(len(ys) - 1):
        y0, y1 = float(ys[i]), float(ys[i + 1])
        if (y0 <= NET_Y_M <= y1) or (y1 <= NET_Y_M <= y0):
            dy = y1 - y0
            if abs(dy) < 1e-6:
                return float(pts3d[i, 2])
            frac = float(np.clip((NET_Y_M - y0) / dy, 0.0, 1.0))
            return float(pts3d[i, 2] + frac * (pts3d[i + 1, 2] - pts3d[i, 2]))
    return None


def _fit_shot_hypothesis(
    cal: CalibrationData,
    uv: np.ndarray,
    t_rel: np.ndarray,
    a0: SideAnchor,
    a1: SideAnchor,
    s0: str,
    s1: str,
    v_terminal: float = 6.7,
) -> ShotHypothesis | None:
    """Fit RK4 (or Ray-Y fallback for <5 frames) and score a `(s0, s1)` endpoint hypothesis."""
    dur = float(t_rel[-1])
    if dur < 0.04:
        return None

    if len(uv) >= 5 and dur >= 0.08:
        p0_init = np.array(a0[:3], dtype=np.float64)
        p1_init = np.array(a1[:3], dtype=np.float64)
        v_init = (p1_init - p0_init) / max(0.08, dur)
        v_init[2] += 0.5 * GRAVITY_MPS2 * dur
        x_init = np.concatenate([p0_init, v_init])
        lb = np.array([-2.0, -2.0, 0.0, -55.0, -75.0, -40.0], dtype=np.float64)
        ub = np.array([8.1, 15.4, 5.0, 55.0, 75.0, 55.0], dtype=np.float64)
        x_init = np.clip(x_init, lb + 1e-3, ub - 1e-3)
        w0 = 20.0 if a0[5] else 6.0
        w1 = 20.0 if a1[5] else 6.0

        def residuals(params: np.ndarray) -> np.ndarray:
            pts_sim, _ = simulate_shuttle_3d(
                params[:3], params[3:], t_rel, v_terminal=v_terminal, max_dt=0.03
            )
            proj = project_3d_to_pixel(cal, pts_sim)
            r_pix = (proj - uv).ravel()
            r_p0 = (pts_sim[0] - p0_init) * w0
            r_p1 = (pts_sim[-1] - p1_init) * w1
            z_pen = np.minimum(0.0, pts_sim[:, 2]) * 40.0
            return np.concatenate([r_pix, r_p0, r_p1, z_pen])

        res = least_squares(
            residuals, x_init, bounds=(lb, ub), loss="soft_l1", f_scale=6.0, max_nfev=35
        )
        pts3d, _ = simulate_shuttle_3d(
            res.x[:3], res.x[3:], t_rel, v_terminal=v_terminal, max_dt=0.015
        )
        proj = project_3d_to_pixel(cal, pts3d)
        rms = float(np.sqrt(np.mean(np.sum((proj - uv) ** 2, axis=1))))
        v0_speed = float(np.linalg.norm(res.x[3:]))
    else:
        ray_pts: list[tuple[float, float, float]] = []
        for i in range(len(uv)):
            alpha = float(t_rel[i] / dur)
            target_y = a0[1] + alpha * (a1[1] - a0[1])
            pt = _ray_intersect_y(cal, float(uv[i, 0]), float(uv[i, 1]), target_y)
            if pt is None:
                return None
            ray_pts.append((pt[0], pt[1], float(np.clip(pt[2], 0.0, 9.5))))
        pts3d = np.array(ray_pts, dtype=np.float64)
        rms = 10.0
        v0_speed = float(np.linalg.norm(pts3d[-1] - pts3d[0]) / max(dur, 0.04))

    if rms >= 38.0:
        return None
    if not (
        np.all(pts3d[:, 0] >= -2.5)
        and np.all(pts3d[:, 0] <= 8.6)
        and np.all(pts3d[:, 1] >= -2.5)
        and np.all(pts3d[:, 1] <= 15.9)
        and np.max(pts3d[:, 2]) <= 10.5
        and np.min(pts3d[:, 2]) >= -0.8
    ):
        return None

    score = rms + 4.0 * (a0[3] + a1[3]) + 3.0 * (a0[4] + a1[4])
    if s0 == s1:
        score += 22.0
    z_net = _net_crossing_z(pts3d)
    if z_net is not None and z_net < 1.15:
        score += (1.15 - z_net) * 25.0
    if v0_speed > 95.0:
        score += (v0_speed - 95.0) * 0.5
    if v0_speed < 3.5 and dur > 0.25:
        score += 15.0
    if float(np.max(pts3d[:, 2])) > 9.5:
        score += 25.0

    return (float(score), rms, pts3d, s0, s1)


def _solve_shot_hypotheses(
    cal: CalibrationData,
    shot: list[ShuttlePoint],
    players_by_frame: dict[int, list[PlayerDetection]],
    v_terminal: float,
) -> list[ShotHypothesis]:
    """Evaluate all plausible `(start_side, end_side)` hypotheses for `shot`."""
    if len(shot) < 2:
        return []
    t_arr = np.array([sp.timestamp_s for sp in shot], dtype=np.float64)
    t_rel = t_arr - t_arr[0]
    if float(t_rel[-1]) < 0.04:
        return []
    uv = np.array([[float(sp.x), float(sp.y)] for sp in shot], dtype=np.float64)  # type: ignore[arg-type]

    anchors0 = {
        s: _find_side_anchor(cal, float(uv[0, 0]), float(uv[0, 1]), shot[0].frame_idx, players_by_frame, s)
        for s in _SIDES
    }
    anchors1 = {
        s: _find_side_anchor(cal, float(uv[-1, 0]), float(uv[-1, 1]), shot[-1].frame_idx, players_by_frame, s)
        for s in _SIDES
    }

    hyps: list[ShotHypothesis] = []
    for s0, s1 in _HYPOTHESES:
        a0, a1 = anchors0[s0], anchors1[s1]
        if a0 is None or a1 is None:
            continue
        fit = _fit_shot_hypothesis(cal, uv, t_rel, a0, a1, s0, s1, v_terminal=v_terminal)
        if fit is not None:
            hyps.append(fit)
    return hyps


def _maybe_split_high_rms_shot(
    shot: list[ShuttlePoint], hyps: list[ShotHypothesis]
) -> tuple[list[ShuttlePoint], list[ShuttlePoint]] | None:
    """Split a long shot into two piecewise-quadratic arcs if a hidden hit produced high RMS."""
    if len(shot) < 16:
        return None
    best_rms = min((h[1] for h in hyps), default=999.0)
    if hyps and best_rms <= 24.0:
        return None

    ts = np.array([sp.timestamp_s for sp in shot], dtype=np.float64)
    uv = np.array([[float(sp.x), float(sp.y)] for sp in shot], dtype=np.float64)  # type: ignore[arg-type]
    rms_full = _poly2d_rms(ts, uv)
    if rms_full < 4.0:
        return None

    best_j = -1
    best_split_rms = rms_full
    n = len(shot)
    for j in range(5, n - 5):
        r1 = _poly2d_rms(ts[:j], uv[:j])
        r2 = _poly2d_rms(ts[j:], uv[j:])
        comb_rms = float(np.sqrt((j * r1 * r1 + (n - j) * r2 * r2) / n))
        if comb_rms < best_split_rms:
            best_split_rms = comb_rms
            best_j = j

    if best_j > 0 and best_split_rms < 0.55 * rms_full and best_split_rms < 12.0:
        return shot[:best_j], shot[best_j:]
    return None


def _write_shot_coords(
    shot: list[ShuttlePoint], coords_3d: np.ndarray | list[tuple[float, float, float]]
) -> None:
    for sp, pt in zip(shot, coords_3d):
        x, y, z = float(pt[0]), float(pt[1]), max(0.0, float(pt[2]))
        sp.court_xy = (round(x, 3), round(y, 3))
        sp.height_m = round(z, 3)


def _apply_plane_fallback(cal: CalibrationData, shot: list[ShuttlePoint]) -> None:
    """Bounded `Z = 1.8 m` plane fallback when no valid 3D hypothesis succeeded."""
    plane_pts: list[tuple[float, float, float] | None] = []
    in_court_cnt = 0
    for sp in shot:
        xy = pixel_to_court_xy(cal, float(sp.x), float(sp.y), z=1.8)  # type: ignore[arg-type]
        if (
            xy is not None
            and -1.0 <= xy[0] <= COURT_WIDTH_M + 1.0
            and -0.5 <= xy[1] <= COURT_LENGTH_M + 0.5
        ):
            plane_pts.append((float(xy[0]), float(xy[1]), 1.8))
            in_court_cnt += 1
        else:
            plane_pts.append(None)
    if in_court_cnt >= 0.7 * len(shot):
        for sp, pt in zip(shot, plane_pts):
            if pt is not None:
                sp.court_xy = (round(pt[0], 3), round(pt[1], 3))
                sp.height_m = round(pt[2], 3)


def reconstruct_shuttle_3d_track(
    shuttle_track: list[ShuttlePoint],
    frame_players: list[FramePlayers],
    calibration: CalibrationData | None,
    v_terminal: float = 6.7,
) -> list[ShuttlePoint]:
    """Reconstruct court `(X, Y)` and height `Z` onto `ShuttlePoint`s using cross-net RK4 & rally Viterbi."""
    out = [sp.model_copy() for sp in shuttle_track]
    for sp in out:
        sp.court_xy = None
        sp.height_m = None

    if calibration is None or not out:
        return out

    players_by_frame: dict[int, list[PlayerDetection]] = {
        fp.frame_idx: fp.players for fp in frame_players
    }
    raw_shots = segment_shuttle_shots(out)

    # First pass: generate hypotheses and split any merged shot with hidden reversal (high RMS)
    shots: list[list[ShuttlePoint]] = []
    shot_hyps: list[list[ShotHypothesis]] = []
    for sh in raw_shots:
        hyps = _solve_shot_hypotheses(calibration, sh, players_by_frame, v_terminal)
        split = _maybe_split_high_rms_shot(sh, hyps)
        if split is not None:
            left, right = split
            shots.extend([left, right])
            shot_hyps.append(_solve_shot_hypotheses(calibration, left, players_by_frame, v_terminal))
            shot_hyps.append(_solve_shot_hypotheses(calibration, right, players_by_frame, v_terminal))
        else:
            shots.append(sh)
            shot_hyps.append(hyps)

    # Rally-level Viterbi DP over shots with >= 1 valid hypothesis
    valid_indices = [idx for idx, hs in enumerate(shot_hyps) if hs]
    chosen: dict[int, ShotHypothesis] = {}
    if valid_indices:
        dp: list[list[float]] = []
        back: list[list[int]] = []

        first_idx = valid_indices[0]
        dp.append([h[0] for h in shot_hyps[first_idx]])
        back.append([-1] * len(shot_hyps[first_idx]))

        for step in range(1, len(valid_indices)):
            prev_idx = valid_indices[step - 1]
            curr_idx = valid_indices[step]
            gap = shots[curr_idx][0].frame_idx - shots[prev_idx][-1].frame_idx
            mismatch_pen = 25.0 if gap <= 5 else (8.0 if gap <= 18 else 0.0)

            prev_hyps = shot_hyps[prev_idx]
            curr_hyps = shot_hyps[curr_idx]
            prev_dp = dp[-1]

            cur_dp: list[float] = []
            cur_back: list[int] = []
            for h_cur in curr_hyps:
                best_val = float("inf")
                best_k = 0
                s0_cur = h_cur[3]
                for k, h_prev in enumerate(prev_hyps):
                    trans = 0.0 if h_prev[4] == s0_cur else mismatch_pen
                    val = prev_dp[k] + trans + h_cur[0]
                    if val < best_val:
                        best_val = val
                        best_k = k
                cur_dp.append(best_val)
                cur_back.append(best_k)
            dp.append(cur_dp)
            back.append(cur_back)

        k_best = int(np.argmin(dp[-1]))
        for step in range(len(valid_indices) - 1, -1, -1):
            shot_idx = valid_indices[step]
            chosen[shot_idx] = shot_hyps[shot_idx][k_best]
            k_best = back[step][k_best]

    for idx, sh in enumerate(shots):
        if idx in chosen:
            _write_shot_coords(sh, chosen[idx][2])
        else:
            _apply_plane_fallback(calibration, sh)

    return out
