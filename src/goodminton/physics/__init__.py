"""Hit detection and 3D aerodynamic speed solver."""

from goodminton.physics.hits import detect_hits
from goodminton.physics.speed_3d import estimate_shot_speed_3d, simulate_shuttle_3d

__all__ = ["detect_hits", "estimate_shot_speed_3d", "simulate_shuttle_3d"]
