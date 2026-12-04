"""3D aerodynamic shuttlecock trajectory reconstruction for accurate minimap display."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from goodminton.calibration.court_model import COURT_LENGTH_M, COURT_WIDTH_M
from goodminton.calibration.geometry import (
    pixel_to_court_xy,
    pixel_to_ray_3d,
    project_3d_to_pixel,
)
from goodminton.core.types import CalibrationData, FramePlayers, PlayerDetection, ShuttlePoint
from goodminton.physics.speed_3d import GRAVITY_MPS2, simulate_shuttle_3d


def segment_shuttle_shots(points: list[ShuttlePoint]) -> list[list[ShuttlePoint]]:
    """Split visible shuttle observations into individual flight shots at gaps, jumps, or hit reversals."""
    vis = [p for p in points if p.visible and p.x is not None and p.y is not None]
    if not vis:
        return []

    shots: list[list[ShuttlePoint]] = [[vis[0]]]
    for i in range(1, len(vis)):
        prev = shots[-1][-1]
        curr = vis[i]
        dt = curr.frame_idx - prev.frame_idx
        step = float(np.hypot(float(curr.x) - float(prev.x), float(curr.y) - float(prev.y)))  # type: ignore[arg-type]
        if dt > 3 or step > 150.0 * max(1, dt):
            shots.append([curr])
            continue

        if len(shots[-1]) >= 2:
            p0 = shots[-1][-2]
            v1 = np.array([float(prev.x) - float(p0.x), float(prev.y) - float(p0.y)], dtype=np.float64)  # type: ignore[arg-type]
            v2 = np.array([float(curr.x) - float(prev.x), float(curr.y) - float(prev.y)], dtype=np.float64)  # type: ignore[arg-type]
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n1 > 8.0 and n2 > 8.0:
                cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                if float(np.degrees(np.arccos(cos_a))) > 58.0:
                    shots.append([curr])
                    continue

        shots[-1].append(curr)
    return shots


def _find_player_anchor(
    cal: CalibrationData,
    u: float,
    v: float,
    f_idx: int,
    players_by_frame: dict[int, list[PlayerDetection]],
) -> tuple[float, float, float, str] | None:
    """Match a shuttle ray `(u, v)` near `f_idx` against the closest player's vertical cylinder."""
    o, d = pixel_to_ray_3d(cal, u, v)
    denom = float(d[0] * d[0] + d[1] * d[1])
    if denom < 1e-9:
        return None

    best: tuple[float, float, float, str] | None = None
    best_dist = 1.65
    for df in (0, -1, 1, -2, 2, -3, 3):
        pls = players_by_frame.get(f_idx + df)
        if not pls:
            continue
        for pl in pls:
            px, py = float(pl.court_xy[0]), float(pl.court_xy[1])
            s = ((px - float(o[0])) * float(d[0]) + (py - float(o[1])) * float(d[1])) / denom
            if s <= 0.1:
                continue
            rx, ry, rz = o + s * d
            dxy = float(np.hypot(float(rx) - px, float(ry) - py))
            if dxy < best_dist and 0.10 <= float(rz) <= 3.30:
                best_dist = dxy
                best = (px, py, float(np.clip(rz, 0.25, 3.0)), str(pl.team))
        if best is not None:
            break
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


def _write_shot_coords(
    shot: list[ShuttlePoint], coords_3d: np.ndarray | list[tuple[float, float, float]]
) -> None:
    for sp, pt in zip(shot, coords_3d):
        x, y, z = float(pt[0]), float(pt[1]), max(0.0, float(pt[2]))
        sp.court_xy = (round(x, 3), round(y, 3))
        sp.height_m = round(z, 3)


def reconstruct_shuttle_3d_track(
    shuttle_track: list[ShuttlePoint],
    frame_players: list[FramePlayers],
    calibration: CalibrationData | None,
    v_terminal: float = 6.7,
) -> list[ShuttlePoint]:
    """Reconstruct court `(X, Y)` and height `Z` onto `ShuttlePoint`s using RK4 drag physics & player anchors."""
    out = [sp.model_copy() for sp in shuttle_track]
    for sp in out:
        sp.court_xy = None
        sp.height_m = None

    if calibration is None or not out:
        return out

    players_by_frame: dict[int, list[PlayerDetection]] = {
        fp.frame_idx: fp.players for fp in frame_players
    }
    shots = segment_shuttle_shots(out)

    for shot in shots:
        if len(shot) < 2:
            continue
        t_arr = np.array([sp.timestamp_s for sp in shot], dtype=np.float64)
        t_rel = t_arr - t_arr[0]
        dur = float(t_rel[-1])
        if dur < 0.04:
            continue
        uv = np.array([[float(sp.x), float(sp.y)] for sp in shot], dtype=np.float64)  # type: ignore[arg-type]

        a0 = _find_player_anchor(calibration, float(uv[0, 0]), float(uv[0, 1]), shot[0].frame_idx, players_by_frame)
        a1 = _find_player_anchor(calibration, float(uv[-1, 0]), float(uv[-1, 1]), shot[-1].frame_idx, players_by_frame)

        # If shot endpoint descends toward floor with no receiving player, project onto Z=0 floor
        if a1 is None and len(shot) >= 4 and (uv[-1, 1] - uv[-2, 1]) > 0.0:
            fxy = pixel_to_court_xy(calibration, float(uv[-1, 0]), float(uv[-1, 1]), z=0.0)
            if (
                fxy is not None
                and -1.2 <= fxy[0] <= COURT_WIDTH_M + 1.2
                and -1.2 <= fxy[1] <= COURT_LENGTH_M + 1.2
            ):
                a1 = (float(fxy[0]), float(fxy[1]), 0.15, "floor")

        # Tier 1: Full 3D RK4 aerodynamic drag optimization anchored by start/end rays & players
        if len(shot) >= 5 and a0 is not None and a1 is not None:
            p0_init = np.array(a0[:3], dtype=np.float64)
            p1_init = np.array(a1[:3], dtype=np.float64)
            v_init = (p1_init - p0_init) / max(0.08, dur)
            v_init[2] += 0.5 * GRAVITY_MPS2 * dur
            x_init = np.concatenate([p0_init, v_init])
            lb = np.array([-2.0, -2.0, 0.0, -55.0, -70.0, -40.0], dtype=np.float64)
            ub = np.array([8.1, 15.4, 4.0, 55.0, 70.0, 50.0], dtype=np.float64)
            x_init = np.clip(x_init, lb + 1e-3, ub - 1e-3)
            end_w = 20.0 if a1[3] != "floor" else 12.0

            def residuals(params: np.ndarray) -> np.ndarray:
                pts3d, _ = simulate_shuttle_3d(
                    params[:3], params[3:], t_rel, v_terminal=v_terminal, max_dt=0.025
                )
                proj = project_3d_to_pixel(calibration, pts3d)
                r_pix = (proj - uv).ravel()
                r_p0 = (pts3d[0] - p0_init) * 28.0
                r_p1 = (pts3d[-1] - p1_init) * end_w
                z_pen = np.minimum(0.0, pts3d[:, 2]) * 40.0
                return np.concatenate([r_pix, r_p0, r_p1, z_pen])

            res = least_squares(
                residuals, x_init, bounds=(lb, ub), loss="soft_l1", f_scale=6.0, max_nfev=45
            )
            pts3d, _ = simulate_shuttle_3d(
                res.x[:3], res.x[3:], t_rel, v_terminal=v_terminal, max_dt=0.01
            )
            proj = project_3d_to_pixel(calibration, pts3d)
            rms = float(np.sqrt(np.mean(np.sum((proj - uv) ** 2, axis=1))))
            in_bounds = (
                np.all(pts3d[:, 0] >= -2.5)
                and np.all(pts3d[:, 0] <= 8.6)
                and np.all(pts3d[:, 1] >= -2.5)
                and np.all(pts3d[:, 1] <= 15.9)
                and np.all(pts3d[:, 2] <= 10.5)
            )
            if rms < 35.0 and in_bounds:
                _write_shot_coords(shot, pts3d)
                continue

        # Tier 2: Player-anchored Ray-Y depth interpolation fallback
        if a0 is not None and a1 is not None:
            pts_fallback: list[tuple[float, float, float]] = []
            valid = True
            for i in range(len(shot)):
                alpha = float(t_rel[i] / dur)
                target_y = a0[1] + alpha * (a1[1] - a0[1])
                pt = _ray_intersect_y(calibration, float(uv[i, 0]), float(uv[i, 1]), target_y)
                if pt is None or not (-2.5 <= pt[0] <= 8.6 and -2.5 <= pt[1] <= 15.9):
                    valid = False
                    break
                pts_fallback.append((pt[0], pt[1], float(np.clip(pt[2], 0.0, 9.5))))
            if valid and len(pts_fallback) == len(shot):
                _write_shot_coords(shot, pts_fallback)
                continue

        # Tier 3: Bounded mid-air plane fallback (Z = 1.8 m) for unanchored fragments
        plane_pts: list[tuple[float, float, float] | None] = []
        in_court_cnt = 0
        for i in range(len(shot)):
            xy = pixel_to_court_xy(calibration, float(uv[i, 0]), float(uv[i, 1]), z=1.8)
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

    return out
