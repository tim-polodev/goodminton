"""Canonical BWF badminton doubles court 3D model (meters)."""

from __future__ import annotations

COURT_WIDTH_M = 6.10
COURT_LENGTH_M = 13.40
SINGLES_INSET_M = 0.46
NET_Y_M = 6.70
NET_POST_HEIGHT_M = 1.55
NET_CENTER_HEIGHT_M = 1.524

X_COORDS: dict[str, float] = {
    "dl": 0.00,
    "sl": 0.46,
    "c": 3.05,
    "sr": 5.64,
    "dr": 6.10,
}

Y_COORDS: dict[str, float] = {
    "near_base": 0.00,
    "near_long": 0.76,
    "near_short": 4.72,
    "net": 6.70,
    "far_short": 8.68,
    "far_long": 12.64,
    "far_base": 13.40,
}

# Canonical 3D keypoints (X, Y, Z) in meters.
# Origin (0, 0, 0) = near-left doubles corner; +X = right, +Y = toward far baseline, +Z = up.
COURT_KEYPOINTS_3D: dict[str, tuple[float, float, float]] = {
    # Near baseline (Y = 0.00)
    "near_base_dl": (0.00, 0.00, 0.0),
    "near_base_sl": (0.46, 0.00, 0.0),
    "near_base_c": (3.05, 0.00, 0.0),
    "near_base_sr": (5.64, 0.00, 0.0),
    "near_base_dr": (6.10, 0.00, 0.0),
    # Near doubles long service line (Y = 0.76)
    "near_long_dl": (0.00, 0.76, 0.0),
    "near_long_sl": (0.46, 0.76, 0.0),
    "near_long_c": (3.05, 0.76, 0.0),
    "near_long_sr": (5.64, 0.76, 0.0),
    "near_long_dr": (6.10, 0.76, 0.0),
    # Near short service line (Y = 4.72)
    "near_short_dl": (0.00, 4.72, 0.0),
    "near_short_sl": (0.46, 4.72, 0.0),
    "near_short_c": (3.05, 4.72, 0.0),
    "near_short_sr": (5.64, 4.72, 0.0),
    "near_short_dr": (6.10, 4.72, 0.0),
    # Net bases & posts (Y = 6.70)
    "net_left_base": (0.00, 6.70, 0.0),
    "net_right_base": (6.10, 6.70, 0.0),
    "net_left_top": (0.00, 6.70, NET_POST_HEIGHT_M),
    "net_right_top": (6.10, 6.70, NET_POST_HEIGHT_M),
    "net_center_top": (3.05, 6.70, NET_CENTER_HEIGHT_M),
    # Far short service line (Y = 8.68)
    "far_short_dl": (0.00, 8.68, 0.0),
    "far_short_sl": (0.46, 8.68, 0.0),
    "far_short_c": (3.05, 8.68, 0.0),
    "far_short_sr": (5.64, 8.68, 0.0),
    "far_short_dr": (6.10, 8.68, 0.0),
    # Far doubles long service line (Y = 12.64)
    "far_long_dl": (0.00, 12.64, 0.0),
    "far_long_sl": (0.46, 12.64, 0.0),
    "far_long_c": (3.05, 12.64, 0.0),
    "far_long_sr": (5.64, 12.64, 0.0),
    "far_long_dr": (6.10, 12.64, 0.0),
    # Far baseline (Y = 13.40)
    "far_base_dl": (0.00, 13.40, 0.0),
    "far_base_sl": (0.46, 13.40, 0.0),
    "far_base_c": (3.05, 13.40, 0.0),
    "far_base_sr": (5.64, 13.40, 0.0),
    "far_base_dr": (6.10, 13.40, 0.0),
}

# Line segments (start_3d, end_3d) representing white BWF floor lines
COURT_LINES_3D: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = [
    # Longitudinal lines
    ((0.00, 0.00, 0.0), (0.00, 13.40, 0.0)),  # doubles left
    ((0.46, 0.00, 0.0), (0.46, 13.40, 0.0)),  # singles left
    ((5.64, 0.00, 0.0), (5.64, 13.40, 0.0)),  # singles right
    ((6.10, 0.00, 0.0), (6.10, 13.40, 0.0)),  # doubles right
    # Center service lines (only between baseline and short service line)
    ((3.05, 0.00, 0.0), (3.05, 4.72, 0.0)),
    ((3.05, 8.68, 0.0), (3.05, 13.40, 0.0)),
    # Transverse lines
    ((0.00, 0.00, 0.0), (6.10, 0.00, 0.0)),
    ((0.00, 0.76, 0.0), (6.10, 0.76, 0.0)),
    ((0.00, 4.72, 0.0), (6.10, 4.72, 0.0)),
    ((0.00, 8.68, 0.0), (6.10, 8.68, 0.0)),
    ((0.00, 12.64, 0.0), (6.10, 12.64, 0.0)),
    ((0.00, 13.40, 0.0), (6.10, 13.40, 0.0)),
]

NET_LINES_3D: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = [
    ((0.00, 6.70, 0.0), (0.00, 6.70, NET_POST_HEIGHT_M)),  # left post
    ((6.10, 6.70, 0.0), (6.10, 6.70, NET_POST_HEIGHT_M)),  # right post
    ((0.00, 6.70, NET_POST_HEIGHT_M), (3.05, 6.70, NET_CENTER_HEIGHT_M)),  # top tape L
    ((3.05, 6.70, NET_CENTER_HEIGHT_M), (6.10, 6.70, NET_POST_HEIGHT_M)),  # top tape R
    ((0.00, 6.70, 0.79), (6.10, 6.70, 0.76)),  # bottom tape
]


def is_in_doubles_bounds(x: float, y: float, margin_m: float = 0.0) -> bool:
    """Check whether (x, y) lies inside BWF doubles boundaries (+ optional margin)."""
    return (
        -margin_m <= x <= COURT_WIDTH_M + margin_m
        and -margin_m <= y <= COURT_LENGTH_M + margin_m
    )


def is_in_singles_bounds(x: float, y: float, margin_m: float = 0.0) -> bool:
    """Check whether (x, y) lies inside BWF singles boundaries (+ optional margin)."""
    return (
        (SINGLES_INSET_M - margin_m) <= x <= (COURT_WIDTH_M - SINGLES_INSET_M + margin_m)
        and -margin_m <= y <= COURT_LENGTH_M + margin_m
    )
