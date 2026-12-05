"""Camera calibration, 3D-to-pixel projection, ray casting, and overlays."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares

from goodminton.calibration.court_model import (
    COURT_KEYPOINTS_3D,
    COURT_LINES_3D,
    NET_LINES_3D,
)
from goodminton.core.types import CalibrationData


def _build_K(fx: float, width: int, height: int) -> np.ndarray:
    return np.array(
        [[fx, 0.0, width * 0.5], [0.0, fx, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _compute_homography(
    K: np.ndarray, rvec: np.ndarray, tvec: np.ndarray
) -> list[list[float]]:
    R, _ = cv2.Rodrigues(rvec)
    # Planar homography for Z = 0: [r1, r2, t]
    H = K @ np.column_stack([R[:, 0], R[:, 1], tvec.reshape(3)])
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H.tolist()


def solve_calibration(
    keypoints_2d: dict[str, tuple[float, float]],
    image_size: tuple[int, int],
    method: str = "manual",
    optimize_intrinsics: bool = True,
    focal_scales: tuple[float, ...] | None = None,
) -> CalibrationData:
    """Solve camera intrinsics (fx, k1, k2) and extrinsics (rvec, tvec) from BWF keypoints."""
    width, height = image_size
    valid_names = [k for k in keypoints_2d if k in COURT_KEYPOINTS_3D]
    if len(valid_names) < 6:
        raise ValueError(
            f"At least 6 valid court keypoints are required for calibration; got {len(valid_names)}"
        )

    obj_pts = np.array([COURT_KEYPOINTS_3D[k] for k in valid_names], dtype=np.float64)
    img_pts = np.array([keypoints_2d[k] for k in valid_names], dtype=np.float64)

    dist_zero = np.zeros(5, dtype=np.float64)

    # Check if all keypoints are coplanar (Z == 0); IPPE is exact for planar PnP
    has_z = bool(np.any(np.abs(obj_pts[:, 2]) > 1e-3))
    floor_mask = np.abs(obj_pts[:, 2]) <= 1e-3
    scales = focal_scales if focal_scales is not None else (0.45, 0.55, 0.72, 0.95, 1.2)

    # Try multiple focal guesses if initial solvePnP is poorly conditioned
    best_err = float("inf")
    best_state: tuple[float, np.ndarray, np.ndarray] | None = None
    for scale in scales:
        K_try = _build_K(scale * max(width, height), width, height)
        cands: list[tuple[np.ndarray, np.ndarray]] = []
        if not has_z:
            # Planar PnP: use IPPE / SQPNP and enforce physically valid camera above floor (Z > 0)
            n_sol, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                obj_pts, img_pts, K_try, dist_zero, flags=cv2.SOLVEPNP_IPPE
            )
            cands.extend((rvecs[i], tvecs[i]) for i in range(n_sol))
        else:
            ok, rvec_try, tvec_try = cv2.solvePnP(
                obj_pts, img_pts, K_try, dist_zero, flags=cv2.SOLVEPNP_ITERATIVE
            )
            if ok:
                cands.append((rvec_try, tvec_try))
            # Nearly-coplanar scenes (many floor pts + 1-2 net-post pts) can fail unconstrained
            # iterative PnP; seed from planar IPPE on floor keypoints first.
            if int(np.sum(floor_mask)) >= 4:
                n_sol, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                    obj_pts[floor_mask], img_pts[floor_mask], K_try, dist_zero, flags=cv2.SOLVEPNP_IPPE
                )
                for i in range(n_sol):
                    ok2, rvec_ref, tvec_ref = cv2.solvePnP(
                        obj_pts,
                        img_pts,
                        K_try,
                        dist_zero,
                        rvec=rvecs[i].copy(),
                        tvec=tvecs[i].copy(),
                        useExtrinsicGuess=True,
                        flags=cv2.SOLVEPNP_ITERATIVE,
                    )
                    if ok2:
                        cands.append((rvec_ref, tvec_ref))

        for rvec_try, tvec_try in cands:
            R_try, _ = cv2.Rodrigues(rvec_try)
            cam_pos = -(R_try.T @ tvec_try.reshape(3))
            if cam_pos[2] <= 0.1:
                continue
            proj, _ = cv2.projectPoints(obj_pts, rvec_try, tvec_try, K_try, dist_zero)
            err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_pts) ** 2, axis=1))))
            if err < best_err:
                best_err = err
                best_state = (scale * max(width, height), rvec_try.reshape(3), tvec_try.reshape(3))

    if best_state is None:
        raise RuntimeError("cv2.solvePnP failed to find an initial camera pose")

    fx_0, rvec_0, tvec_0 = best_state

    if optimize_intrinsics:
        # Parameterize [log(fx), k1, k2, rvec(3), tvec(3)]
        x0 = np.array(
            [np.log(fx_0), 0.0, 0.0, *rvec_0.tolist(), *tvec_0.tolist()],
            dtype=np.float64,
        )
        lb = np.array(
            [np.log(0.25 * max(width, height)), -0.65, -0.04, -np.pi * 2, -np.pi * 2, -np.pi * 2, -30.0, -30.0, -30.0]
        )
        ub = np.array(
            [np.log(3.5 * max(width, height)), 0.35, 0.45, np.pi * 2, np.pi * 2, np.pi * 2, 30.0, 30.0, 50.0]
        )

        def residuals(params: np.ndarray) -> np.ndarray:
            fx = float(np.exp(params[0]))
            k1, k2 = float(params[1]), float(params[2])
            rv = params[3:6].reshape(3, 1)
            tv = params[6:9].reshape(3, 1)
            K = _build_K(fx, width, height)
            dist = np.array([k1, k2, 0.0, 0.0, 0.0], dtype=np.float64)
            proj, _ = cv2.projectPoints(obj_pts, rv, tv, K, dist)
            diff = (proj.reshape(-1, 2) - img_pts).reshape(-1)
            # Gentle regularization on k1, k2 so planar cases stay well-behaved without radial fold-over
            reg = np.array([k1 * 4.0, k2 * 12.0], dtype=np.float64)
            return np.concatenate([diff, reg])

        res = least_squares(residuals, x0, bounds=(lb, ub), loss="soft_l1", f_scale=4.0, max_nfev=300)
        fx_opt = float(np.exp(res.x[0]))
        k1_opt, k2_opt = float(res.x[1]), float(res.x[2])
        rvec_opt = res.x[3:6].reshape(3, 1)
        tvec_opt = res.x[6:9].reshape(3, 1)
        K_opt = _build_K(fx_opt, width, height)
        dist_opt = np.array([k1_opt, k2_opt, 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        K_opt = _build_K(fx_0, width, height)
        dist_opt = dist_zero
        rvec_opt = rvec_0.reshape(3, 1)
        tvec_opt = tvec_0.reshape(3, 1)

    proj_final, _ = cv2.projectPoints(obj_pts, rvec_opt, tvec_opt, K_opt, dist_opt)
    proj_2d = proj_final.reshape(-1, 2)
    pt_errs = np.linalg.norm(proj_2d - img_pts, axis=1)
    rms_err = float(np.sqrt(np.mean(pt_errs ** 2)))

    per_point = {name: round(float(err), 3) for name, err in zip(valid_names, pt_errs)}

    return CalibrationData(
        image_width=width,
        image_height=height,
        camera_matrix=K_opt.tolist(),
        dist_coeffs=dist_opt.tolist(),
        rvec=rvec_opt.reshape(3).tolist(),
        tvec=tvec_opt.reshape(3).tolist(),
        homography_court_to_img=_compute_homography(K_opt, rvec_opt, tvec_opt),
        keypoints_2d={k: (round(float(keypoints_2d[k][0]), 2), round(float(keypoints_2d[k][1]), 2)) for k in valid_names},
        reprojection_error_px=round(rms_err, 3),
        per_point_errors_px=per_point,
        method=method,
    )


def project_3d_to_pixel(cal: CalibrationData, pts_3d: np.ndarray) -> np.ndarray:
    """Project (N, 3) 3D court coordinates (meters) to distorted (N, 2) image pixels."""
    pts = np.asarray(pts_3d, dtype=np.float64).reshape(-1, 3)
    K = np.asarray(cal.camera_matrix, dtype=np.float64)
    dist = np.asarray(cal.dist_coeffs, dtype=np.float64)
    rvec = np.asarray(cal.rvec, dtype=np.float64).reshape(3, 1)
    tvec = np.asarray(cal.tvec, dtype=np.float64).reshape(3, 1)
    proj, _ = cv2.projectPoints(pts, rvec, tvec, K, dist)
    return proj.reshape(-1, 2)


def pixel_to_ray_3d(cal: CalibrationData, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """Convert image pixel (u, v) into (camera_origin_3d, unit_ray_dir_3d) in court frame."""
    K = np.asarray(cal.camera_matrix, dtype=np.float64)
    dist = np.asarray(cal.dist_coeffs, dtype=np.float64)
    rvec = np.asarray(cal.rvec, dtype=np.float64).reshape(3, 1)
    tvec = np.asarray(cal.tvec, dtype=np.float64).reshape(3)

    pt = np.array([[[u, v]]], dtype=np.float64)
    undist = cv2.undistortPoints(pt, K, dist, P=None)
    ray_cam = np.array([undist[0, 0, 0], undist[0, 0, 1], 1.0], dtype=np.float64)

    R, _ = cv2.Rodrigues(rvec)
    origin_world = -(R.T @ tvec)
    dir_world = R.T @ ray_cam
    dir_world /= np.linalg.norm(dir_world) + 1e-12
    return origin_world, dir_world


def pixel_to_court_xy(
    cal: CalibrationData, u: float, v: float, z: float = 0.0
) -> tuple[float, float] | None:
    """Intersect camera ray from pixel (u, v) with horizontal plane Z = z."""
    origin, ray = pixel_to_ray_3d(cal, u, v)
    if abs(ray[2]) < 1e-6:
        return None
    s = (z - origin[2]) / ray[2]
    if s <= 0:
        return None
    pt = origin + s * ray
    return float(pt[0]), float(pt[1])


def pixel_to_height_at_xy(
    cal: CalibrationData, u: float, v: float, target_x: float, target_y: float
) -> float | None:
    """Estimate 3D height Z along pixel ray closest to vertical line at (target_x, target_y)."""
    origin, ray = pixel_to_ray_3d(cal, u, v)
    denom = ray[0] * ray[0] + ray[1] * ray[1]
    if denom < 1e-8:
        return None
    dx = target_x - origin[0]
    dy = target_y - origin[1]
    s = (dx * ray[0] + dy * ray[1]) / denom
    if s <= 0:
        return None
    return float(origin[2] + s * ray[2])


def _sample_line_polyline(
    cal: CalibrationData, p0: tuple[float, float, float], p1: tuple[float, float, float], steps: int = 24
) -> np.ndarray:
    t = np.linspace(0.0, 1.0, steps)[:, None]
    pts = (1.0 - t) * np.asarray(p0)[None, :] + t * np.asarray(p1)[None, :]
    return project_3d_to_pixel(cal, pts)


def get_projected_wireframe(cal: CalibrationData) -> dict[str, list[list[list[float]]]]:
    """Return sampled distorted polylines for court lines and net lines (for UI/rendering)."""
    court_polys = [
        _sample_line_polyline(cal, p0, p1, steps=20).round(2).tolist()
        for p0, p1 in COURT_LINES_3D
    ]
    net_polys = [
        _sample_line_polyline(cal, p0, p1, steps=12).round(2).tolist()
        for p0, p1 in NET_LINES_3D
    ]
    return {"court_lines": court_polys, "net_lines": net_polys}


def draw_court_overlay(
    frame_bgr: np.ndarray,
    cal: CalibrationData,
    draw_labels: bool = True,
    alpha: float = 1.0,
    line_thickness: int = 2,
    court_polys: list[np.ndarray] | None = None,
    net_polys: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Draw projected BWF court lines, net wireframe, and optional keypoints onto a frame."""
    alpha_clamped = float(np.clip(alpha, 0.0, 1.0))
    if alpha_clamped <= 0.0 and not draw_labels:
        return frame_bgr.copy()

    out = frame_bgr.copy()
    if alpha_clamped > 0.0:
        c_polys = (
            court_polys
            if court_polys is not None
            else [
                _sample_line_polyline(cal, p0, p1, steps=24).astype(np.int32)
                for p0, p1 in COURT_LINES_3D
            ]
        )
        n_polys = (
            net_polys
            if net_polys is not None
            else [
                _sample_line_polyline(cal, p0, p1, steps=16).astype(np.int32)
                for p0, p1 in NET_LINES_3D
            ]
        )
        layer = frame_bgr.copy()
        for pts in c_polys:
            cv2.polylines(
                layer,
                [pts],
                isClosed=False,
                color=(0, 255, 128),
                thickness=line_thickness,
                lineType=cv2.LINE_AA,
            )
        for pts in n_polys:
            cv2.polylines(
                layer,
                [pts],
                isClosed=False,
                color=(255, 220, 0),
                thickness=line_thickness,
                lineType=cv2.LINE_AA,
            )
        if alpha_clamped < 1.0:
            cv2.addWeighted(layer, alpha_clamped, frame_bgr, 1.0 - alpha_clamped, 0, out)
        else:
            out = layer

    if draw_labels:
        for name, (u, v) in cal.keypoints_2d.items():
            cv2.circle(out, (int(round(u)), int(round(v))), 5, (0, 140, 255), -1, cv2.LINE_AA)
            cv2.putText(
                out,
                name,
                (int(round(u)) + 6, int(round(v)) - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
    return out
