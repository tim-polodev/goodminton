"""BWF court 3D geometry, camera calibration, and automatic court detection."""

from goodminton.calibration.auto_detect import auto_detect_court
from goodminton.calibration.court_model import (
    COURT_KEYPOINTS_3D,
    COURT_LENGTH_M,
    COURT_LINES_3D,
    COURT_WIDTH_M,
    NET_CENTER_HEIGHT_M,
    NET_LINES_3D,
    NET_POST_HEIGHT_M,
    NET_Y_M,
    is_in_doubles_bounds,
)
from goodminton.calibration.geometry import (
    draw_court_overlay,
    get_projected_wireframe,
    pixel_to_court_xy,
    pixel_to_height_at_xy,
    pixel_to_ray_3d,
    project_3d_to_pixel,
    solve_calibration,
)

__all__ = [
    "COURT_KEYPOINTS_3D",
    "COURT_LENGTH_M",
    "COURT_LINES_3D",
    "COURT_WIDTH_M",
    "NET_CENTER_HEIGHT_M",
    "NET_LINES_3D",
    "NET_POST_HEIGHT_M",
    "NET_Y_M",
    "auto_detect_court",
    "draw_court_overlay",
    "get_projected_wireframe",
    "is_in_doubles_bounds",
    "pixel_to_court_xy",
    "pixel_to_height_at_xy",
    "pixel_to_ray_3d",
    "project_3d_to_pixel",
    "solve_calibration",
]
