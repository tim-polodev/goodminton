"""3D aerodynamic drag solver for shuttlecock launch & average speed estimation."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from goodminton.calibration.geometry import pixel_to_court_xy, project_3d_to_pixel
from goodminton.core.types import CalibrationData, HitEvent, ShotMetrics, ShuttlePoint

GRAVITY_MPS2 = 9.81


def _drag_accel(v: np.ndarray, k_drag: float) -> np.ndarray:
    speed = float(np.linalg.norm(v))
    return np.array([0.0, 0.0, -GRAVITY_MPS2], dtype=np.float64) - (k_drag * speed) * v


def simulate_shuttle_3d(
    p0: np.ndarray,
    v0: np.ndarray,
    times_s: np.ndarray,
    v_terminal: float = 6.7,
    max_dt: float = 0.005,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate 3D quadratic drag ODE with RK4 and evaluate at `times_s` (>= 0)."""
    k_drag = GRAVITY_MPS2 / (v_terminal * v_terminal)
    times = np.asarray(times_s, dtype=np.float64)
    if times.size == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))

    t_max = float(np.max(times))
    n_steps = max(1, int(np.ceil(t_max / max_dt)))
    dt = t_max / n_steps if t_max > 0 else max_dt

    t_grid = np.linspace(0.0, t_max, n_steps + 1)
    p_grid = np.zeros((n_steps + 1, 3), dtype=np.float64)
    v_grid = np.zeros((n_steps + 1, 3), dtype=np.float64)
    p = np.asarray(p0, dtype=np.float64).copy()
    v = np.asarray(v0, dtype=np.float64).copy()
    p_grid[0] = p
    v_grid[0] = v

    for i in range(n_steps):
        k1_p = v
        k1_v = _drag_accel(v, k_drag)
        k2_p = v + 0.5 * dt * k1_v
        k2_v = _drag_accel(k2_p, k_drag)
        k3_p = v + 0.5 * dt * k2_v
        k3_v = _drag_accel(k3_p, k_drag)
        k4_p = v + dt * k3_v
        k4_v = _drag_accel(k4_p, k_drag)

        p = p + (dt / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
        v = v + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        p_grid[i + 1] = p
        v_grid[i + 1] = v

    if t_max <= 1e-9:
        return np.repeat(p_grid[:1], len(times), axis=0), np.repeat(v_grid[:1], len(times), axis=0)

    p_out = np.column_stack([np.interp(times, t_grid, p_grid[:, d]) for d in range(3)])
    v_out = np.column_stack([np.interp(times, t_grid, v_grid[:, d]) for d in range(3)])
    return p_out, v_out


def estimate_shot_speed_3d(
    shot_idx: int,
    rally_idx: int,
    hit_start: HitEvent,
    hit_end: HitEvent | None,
    shuttle_points: list[ShuttlePoint],
    calibration: CalibrationData,
    v_terminal: float = 6.7,
) -> ShotMetrics:
    """Estimate launch and average 3D shuttle speed for a single shot."""
    t0 = hit_start.timestamp_s
    if hit_end is not None:
        t1 = hit_end.timestamp_s
        end_frame = hit_end.frame_idx
    else:
        vis_after = [sp for sp in shuttle_points if sp.visible]
        t1 = vis_after[-1].timestamp_s if vis_after else t0 + 0.5
        end_frame = vis_after[-1].frame_idx if vis_after else hit_start.frame_idx + 15

    dt_total = max(0.05, t1 - t0)
    p0_prior = (
        np.asarray(hit_start.hit_pos_3d, dtype=np.float64)
        if hit_start.hit_pos_3d is not None
        else None
    )

    p1_prior: np.ndarray | None = None
    if hit_end is not None and hit_end.hit_pos_3d is not None:
        p1_prior = np.asarray(hit_end.hit_pos_3d, dtype=np.float64)
    else:
        # Try projecting last visible shuttle point onto floor (Z=0) as approximate landing
        vis_pts = [sp for sp in shuttle_points if sp.visible and sp.x is not None and sp.y is not None]
        if vis_pts:
            last = vis_pts[-1]
            xy = pixel_to_court_xy(calibration, float(last.x), float(last.y), z=0.0)
            if xy is not None:
                p1_prior = np.array([xy[0], xy[1], 0.0], dtype=np.float64)

    # Tier 1: average 3D flight speed
    avg_speed_kmh: float | None = None
    if p0_prior is not None and p1_prior is not None:
        dist_3d = float(np.linalg.norm(p1_prior - p0_prior))
        tier1 = (dist_3d / dt_total) * 3.6
        if 8.0 <= tier1 <= 360.0:
            avg_speed_kmh = round(tier1, 1)

    # Collect visible observations inside shot window
    obs = [
        sp
        for sp in shuttle_points
        if sp.visible and sp.x is not None and sp.y is not None and (t0 - 0.02) <= sp.timestamp_s <= (t1 + 0.02)
    ]

    if len(obs) >= 4 and p0_prior is not None:
        obs_t = np.maximum(0.0, np.array([sp.timestamp_s - t0 for sp in obs], dtype=np.float64))
        obs_uv = np.array([[sp.x, sp.y] for sp in obs], dtype=np.float64)

        if p1_prior is not None:
            v_guess = (p1_prior - p0_prior) / dt_total
            v_guess[2] += 0.5 * GRAVITY_MPS2 * dt_total
        else:
            # Guess cross-court direction away from hitter side
            vy_dir = 14.0 if (hit_start.hitter_side == "near" or p0_prior[1] < 6.7) else -14.0
            v_guess = np.array([0.0, vy_dir, 4.0], dtype=np.float64)

        x0 = np.concatenate([p0_prior, v_guess])
        lb = np.array(
            [p0_prior[0] - 0.6, p0_prior[1] - 0.8, max(0.05, p0_prior[2] - 0.6), -45.0, -95.0, -45.0]
        )
        ub = np.array(
            [p0_prior[0] + 0.6, p0_prior[1] + 0.8, min(3.8, p0_prior[2] + 0.6), 45.0, 95.0, 45.0]
        )
        x0 = np.clip(x0, lb + 1e-4, ub - 1e-4)

        eval_times = np.append(obs_t, dt_total) if p1_prior is not None else obs_t

        def residuals(params: np.ndarray) -> np.ndarray:
            p_init = params[:3]
            v_init = params[3:6]
            p_sim, _ = simulate_shuttle_3d(p_init, v_init, eval_times, v_terminal=v_terminal, max_dt=0.01)
            p_obs_3d = p_sim[: len(obs_t)]
            proj = project_3d_to_pixel(calibration, p_obs_3d)
            pix_res = (proj - obs_uv).reshape(-1)
            # Prior on initial position (meters -> pixel-equivalent weight ~25 px/m)
            prior_p0 = (p_init - p0_prior) * 28.0
            parts = [pix_res, prior_p0]
            if p1_prior is not None:
                # Softer end anchor to disambiguate depth along ray
                prior_p1 = (p_sim[-1] - p1_prior) * 14.0
                parts.append(prior_p1)
            return np.concatenate(parts)

        res = least_squares(residuals, x0, bounds=(lb, ub), loss="soft_l1", f_scale=10.0, max_nfev=120)
        p_opt = res.x[:3]
        v_opt = res.x[3:6]
        launch_mps = float(np.linalg.norm(v_opt))
        launch_kmh = launch_mps * 3.6

        dense_t = np.linspace(0.0, dt_total, max(10, int(dt_total * 60)))
        p_dense, v_dense = simulate_shuttle_3d(p_opt, v_opt, dense_t, v_terminal=v_terminal, max_dt=0.005)
        proj_obs = project_3d_to_pixel(
            calibration,
            simulate_shuttle_3d(p_opt, v_opt, obs_t, v_terminal=v_terminal, max_dt=0.005)[0],
        )
        reproj_err = float(np.sqrt(np.mean(np.sum((proj_obs - obs_uv) ** 2, axis=1))))

        if 15.0 <= launch_kmh <= 420.0 and reproj_err < 60.0:
            path_len = float(np.sum(np.linalg.norm(np.diff(p_dense, axis=0), axis=1)))
            sim_avg_kmh = (path_len / dt_total) * 3.6
            max_z = float(np.max(p_dense[:, 2]))
            end_p = p_dense[-1]
            # Find zero-crossing for landing XY if shuttle crosses Z=0
            landing = (round(float(end_p[0]), 3), round(float(end_p[1]), 3))
            below = np.where(p_dense[:, 2] <= 0.05)[0]
            if below.size > 0 and below[0] > 0:
                idx_z = int(below[0])
                landing = (round(float(p_dense[idx_z, 0]), 3), round(float(p_dense[idx_z, 1]), 3))

            conf = max(0.1, min(1.0, 1.0 - reproj_err / 60.0))
            return ShotMetrics(
                shot_idx=shot_idx,
                rally_idx=rally_idx,
                start_frame=hit_start.frame_idx,
                end_frame=end_frame,
                start_s=round(t0, 4),
                end_s=round(t1, 4),
                hitter_side=hit_start.hitter_side,
                hitter_slot=hit_start.hitter_slot,
                launch_speed_kmh=round(launch_kmh, 1),
                avg_speed_kmh=round(sim_avg_kmh, 1),
                max_height_m=round(max_z, 3),
                start_pos_3d=(round(float(p_opt[0]), 3), round(float(p_opt[1]), 3), round(float(p_opt[2]), 3)),
                end_pos_3d=(round(float(end_p[0]), 3), round(float(end_p[1]), 3), round(float(end_p[2]), 3)),
                landing_xy=landing,
                reproj_error_px=round(reproj_err, 2),
                method="tier2_drag3d",
                confidence=round(conf, 3),
            )

    return ShotMetrics(
        shot_idx=shot_idx,
        rally_idx=rally_idx,
        start_frame=hit_start.frame_idx,
        end_frame=end_frame,
        start_s=round(t0, 4),
        end_s=round(t1, 4),
        hitter_side=hit_start.hitter_side,
        hitter_slot=hit_start.hitter_slot,
        launch_speed_kmh=avg_speed_kmh,
        avg_speed_kmh=avg_speed_kmh,
        max_height_m=None,
        start_pos_3d=hit_start.hit_pos_3d,
        end_pos_3d=tuple(round(float(v), 3) for v in p1_prior) if p1_prior is not None else None,  # type: ignore[arg-type]
        landing_xy=(round(float(p1_prior[0]), 3), round(float(p1_prior[1]), 3)) if p1_prior is not None else None,
        reproj_error_px=None,
        method="tier1_avg",
        confidence=0.45 if avg_speed_kmh is not None else 0.1,
    )
