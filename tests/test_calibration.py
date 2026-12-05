"""Tests for court calibration, projection, ray casting, and FastAPI web UI."""

from __future__ import annotations

import cv2
import numpy as np
from fastapi.testclient import TestClient

from goodminton.calibration.auto_detect import auto_detect_court
from goodminton.calibration.court_model import COURT_KEYPOINTS_3D, COURT_LINES_3D
from goodminton.calibration.geometry import (
    draw_court_overlay,
    pixel_to_court_xy,
    project_3d_to_pixel,
    solve_calibration,
)
from goodminton.core.types import CalibrationData
from goodminton.web.app import create_calibration_app


def make_synthetic_rear_camera_cal() -> CalibrationData:
    """Create a realistic rear-court camera calibration (1080x1920, wide-angle k1=-0.18)."""
    w, h = 1080, 1920
    K = np.array([[1020.0, 0.0, w * 0.5], [0.0, 1020.0, h * 0.5], [0.0, 0.0, 1.0]])
    dist = np.array([-0.18, 0.04, 0.0, 0.0, 0.0])
    # Camera located at (3.05, -2.5, 1.85), tilted slightly downward looking +Y
    cam_pos = np.array([3.05, -2.5, 1.85])
    target = np.array([3.05, 7.5, 0.4])
    forward = target - cam_pos
    forward /= np.linalg.norm(forward)
    up_world = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, up_world)
    right /= np.linalg.norm(right)
    cam_down = np.cross(forward, right)
    R = np.vstack([right, cam_down, forward])
    rvec, _ = cv2.Rodrigues(R)
    tvec = -R @ cam_pos
    return CalibrationData(
        image_width=w,
        image_height=h,
        camera_matrix=K.tolist(),
        dist_coeffs=dist.tolist(),
        rvec=rvec.reshape(3).tolist(),
        tvec=tvec.reshape(3).tolist(),
    )


def test_pnp_distortion_roundtrip_and_ray_intersection() -> None:
    gt_cal = make_synthetic_rear_camera_cal()
    sample_names = [
        "near_short_dl",
        "near_short_sl",
        "near_short_c",
        "near_short_sr",
        "near_short_dr",
        "far_short_dl",
        "far_short_c",
        "far_short_dr",
        "far_base_sl",
        "far_base_sr",
        "net_left_top",
        "net_right_top",
    ]
    pts3 = np.array([COURT_KEYPOINTS_3D[n] for n in sample_names], dtype=np.float64)
    pts2 = project_3d_to_pixel(gt_cal, pts3)
    kps = {n: (float(pts2[i, 0]), float(pts2[i, 1])) for i, n in enumerate(sample_names)}

    solved = solve_calibration(kps, (1080, 1920), method="test", optimize_intrinsics=True)
    assert solved.reprojection_error_px < 1.0
    assert solved.dist_coeffs[0] < -0.05

    # Verify floor ray intersection recovers known (X, Y) at Z=0
    p_test = np.array([[2.1, 9.4, 0.0]])
    uv = project_3d_to_pixel(solved, p_test)[0]
    xy = pixel_to_court_xy(solved, float(uv[0]), float(uv[1]), z=0.0)
    assert xy is not None
    assert abs(xy[0] - 2.1) < 0.05
    assert abs(xy[1] - 9.4) < 0.05


def test_calibration_web_ui_endpoints(tmp_path) -> None:
    gt_cal = make_synthetic_rear_camera_cal()
    dummy_img = np.zeros((1920, 1080, 3), dtype=np.uint8)
    out_json = tmp_path / "calibration.json"

    app = create_calibration_app("dummy.mp4", out_json, median_frame=dummy_img)
    client = TestClient(app)

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "Goodminton Calibration" in r_html.text

    r_info = client.get("/api/info")
    assert r_info.status_code == 200
    assert r_info.json()["width"] == 1080
    assert r_info.json()["height"] == 1920

    r_frame = client.get("/api/frame")
    assert r_frame.status_code == 200
    assert r_frame.headers["content-type"] == "image/jpeg"

    sample_names = [
        "near_short_dl",
        "near_short_c",
        "near_short_dr",
        "far_short_dl",
        "far_short_c",
        "far_short_dr",
        "net_left_top",
        "net_right_top",
    ]
    pts2 = project_3d_to_pixel(gt_cal, np.array([COURT_KEYPOINTS_3D[n] for n in sample_names]))
    kps = {n: [float(pts2[i, 0]), float(pts2[i, 1])] for i, n in enumerate(sample_names)}

    r_solve = client.post("/api/solve", json={"keypoints_2d": kps})
    assert r_solve.status_code == 200
    assert r_solve.json()["calibration"]["reprojection_error_px"] < 1.5

    r_save = client.post("/api/save", json={"keypoints_2d": kps})
    assert r_save.status_code == 200
    assert out_json.exists()


def test_draw_court_overlay_alpha_blending() -> None:
    cal = make_synthetic_rear_camera_cal()
    base = np.full((1920, 1080, 3), 20, dtype=np.uint8)

    hidden = draw_court_overlay(base, cal, draw_labels=False, alpha=0.0, line_thickness=1)
    assert np.array_equal(hidden, base)

    subtle = draw_court_overlay(base, cal, draw_labels=False, alpha=0.18, line_thickness=1)
    opaque = draw_court_overlay(base, cal, draw_labels=False, alpha=1.0, line_thickness=1)
    diff_subtle = float(np.abs(subtle.astype(np.int32) - base.astype(np.int32)).mean())
    diff_opaque = float(np.abs(opaque.astype(np.int32) - base.astype(np.int32)).mean())
    assert 0.0 < diff_subtle < diff_opaque


def _make_synthetic_camera_cal(
    width: int,
    height: int,
    fx: float,
    dist: list[float],
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
) -> CalibrationData:
    K = np.array([[fx, 0.0, width * 0.5], [0.0, fx, height * 0.5], [0.0, 0.0, 1.0]])
    cam = np.array(cam_pos, dtype=np.float64)
    tgt = np.array(target, dtype=np.float64)
    forward = tgt - cam
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    cam_down = np.cross(forward, right)
    R = np.vstack([right, cam_down, forward])
    rvec, _ = cv2.Rodrigues(R)
    tvec = -R @ cam
    return CalibrationData(
        image_width=width,
        image_height=height,
        camera_matrix=K.tolist(),
        dist_coeffs=dist,
        rvec=rvec.reshape(3).tolist(),
        tvec=tvec.reshape(3).tolist(),
    )


def _render_synthetic_court_frame(
    cal: CalibrationData, add_turf_clutter: bool = False
) -> np.ndarray:
    """Render a synthetic green badminton court mat with white lines, net tape, and optional clutter."""
    w, h = cal.image_width, cal.image_height
    frame = np.full((h, w, 3), (45, 45, 45), dtype=np.uint8)

    # Outer green court mat polygon (extending slightly beyond doubles lines)
    mat_corners_3d = np.array(
        [[-0.7, -0.8, 0.0], [6.8, -0.8, 0.0], [6.8, 14.2, 0.0], [-0.7, 14.2, 0.0]],
        dtype=np.float64,
    )
    mat_pts = np.round(project_3d_to_pixel(cal, mat_corners_3d)).astype(np.int32)
    cv2.fillConvexPoly(frame, mat_pts, (90, 140, 50))

    if add_turf_clutter:
        # Flanking darker-green turf strips + bright side floor edges (common in indoor halls)
        for x0, x1 in [(-1.8, -0.7), (6.8, 7.9)]:
            strip_3d = np.array(
                [[x0, -0.8, 0.0], [x1, -0.8, 0.0], [x1, 14.2, 0.0], [x0, 14.2, 0.0]],
                dtype=np.float64,
            )
            strip_pts = np.round(project_3d_to_pixel(cal, strip_3d)).astype(np.int32)
            cv2.fillConvexPoly(frame, strip_pts, (65, 115, 45))
            edge_3d = np.array([[x0, -0.5, 0.0], [x0, 13.8, 0.0]], dtype=np.float64)
            edge_pts = np.round(project_3d_to_pixel(cal, edge_3d)).astype(np.int32)
            cv2.line(frame, tuple(edge_pts[0]), tuple(edge_pts[1]), (210, 215, 210), 4, cv2.LINE_AA)

    # White BWF floor lines
    for p0, p1 in COURT_LINES_3D:
        t = np.linspace(0.0, 1.0, 32)[:, None]
        pts3 = (1.0 - t) * np.asarray(p0)[None, :] + t * np.asarray(p1)[None, :]
        pts2 = np.round(project_3d_to_pixel(cal, pts3)).astype(np.int32)
        cv2.polylines(frame, [pts2], False, (240, 242, 240), thickness=4, lineType=cv2.LINE_AA)

    # Bright white net top tape at Z=1.55
    net_pts = np.round(
        project_3d_to_pixel(
            cal,
            np.array([[0.0, 6.70, 1.55], [3.05, 6.70, 1.524], [6.10, 6.70, 1.55]], dtype=np.float64),
        )
    ).astype(np.int32)
    cv2.polylines(frame, [net_pts], False, (235, 235, 235), thickness=4, lineType=cv2.LINE_AA)
    return frame


def test_auto_detect_court_landscape_16x9() -> None:
    gt_cal = _make_synthetic_camera_cal(
        width=1920,
        height=1080,
        fx=885.0,
        dist=[-0.06, 0.02, 0.0, 0.0, 0.0],
        cam_pos=(3.05, -1.95, 2.5),
        target=(3.05, 8.5, 0.2),
    )
    frame = _render_synthetic_court_frame(gt_cal, add_turf_clutter=True)
    _, cal, diag = auto_detect_court(frame)
    assert cal is not None, f"Auto-detect failed on 16:9 frame: {diag}"
    assert diag["status"] == "ok"
    assert cal.reprojection_error_px < 5.0

    for x_m, y_m in [(2.0, 6.0), (4.5, 10.5)]:
        uv = project_3d_to_pixel(gt_cal, np.array([[x_m, y_m, 0.0]]))[0]
        xy = pixel_to_court_xy(cal, float(uv[0]), float(uv[1]), z=0.0)
        assert xy is not None
        assert abs(xy[0] - x_m) < 0.15
        assert abs(xy[1] - y_m) < 0.15


def test_auto_detect_court_portrait_9x16() -> None:
    gt_cal = make_synthetic_rear_camera_cal()
    frame = _render_synthetic_court_frame(gt_cal, add_turf_clutter=False)
    _, cal, diag = auto_detect_court(frame)
    assert cal is not None, f"Auto-detect failed on 9:16 frame: {diag}"
    assert diag["status"] == "ok"
    assert cal.reprojection_error_px < 5.0

    for x_m, y_m in [(2.0, 6.0), (4.5, 10.5)]:
        uv = project_3d_to_pixel(gt_cal, np.array([[x_m, y_m, 0.0]]))[0]
        xy = pixel_to_court_xy(cal, float(uv[0]), float(uv[1]), z=0.0)
        assert xy is not None
        assert abs(xy[0] - x_m) < 0.15
        assert abs(xy[1] - y_m) < 0.15


def test_solve_calibration_nearly_coplanar_floor_and_net() -> None:
    gt_cal = _make_synthetic_camera_cal(
        width=1920,
        height=1080,
        fx=885.0,
        dist=[-0.06, 0.02, 0.0, 0.0, 0.0],
        cam_pos=(3.05, -1.95, 2.5),
        target=(3.05, 8.5, 0.2),
    )
    floor_names = [
        f"{t}_{l}"
        for t in ("near_short", "far_short", "far_long", "far_base")
        for l in ("dl", "sl", "c", "sr", "dr")
    ]
    sample_names = [*floor_names, "net_left_top", "net_right_top"]
    pts3 = np.array([COURT_KEYPOINTS_3D[n] for n in sample_names], dtype=np.float64)
    pts2 = project_3d_to_pixel(gt_cal, pts3)
    kps = {n: (float(pts2[i, 0]), float(pts2[i, 1])) for i, n in enumerate(sample_names)}

    solved = solve_calibration(kps, (1920, 1080), method="test", optimize_intrinsics=True)
    assert solved.reprojection_error_px < 1.5
    R, _ = cv2.Rodrigues(np.asarray(solved.rvec))
    cam_pos = -(R.T @ np.asarray(solved.tvec))
    assert cam_pos[2] > 1.0
    assert -4.0 < cam_pos[1] < 0.0


