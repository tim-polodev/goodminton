"""Tests for court calibration, projection, ray casting, and FastAPI web UI."""

from __future__ import annotations

import cv2
import numpy as np
from fastapi.testclient import TestClient

from goodminton.calibration.court_model import COURT_KEYPOINTS_3D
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

