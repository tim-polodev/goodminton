"""On-court player filtering wrapper delegating to the persistent 4-slot doubles tracker."""

from __future__ import annotations

import numpy as np

from goodminton.core.types import CalibrationData, PlayerDetection
from goodminton.players.slot_tracker import DoublesSlotTracker, RawPersonDetection


class CourtPlayerFilter:
    """Compatibility wrapper over DoublesSlotTracker for filtering raw detections."""

    def __init__(
        self,
        runoff_x_m: float = 1.4,
        runoff_y_m: float = 2.0,
        max_per_side: int = 2,
        max_occlusion_frames: int = 75,
    ) -> None:
        self.tracker = DoublesSlotTracker(
            runoff_x_m=runoff_x_m,
            runoff_y_m=runoff_y_m,
            max_per_side=max_per_side,
            max_occlusion_frames=max_occlusion_frames,
        )

    def reset(self) -> None:
        self.tracker.reset()

    def filter_frame(
        self,
        raw_detections: list[RawPersonDetection],
        calibration: CalibrationData,
        timestamp_s: float,
        frame_bgr: np.ndarray | None = None,
    ) -> list[PlayerDetection]:
        return self.tracker.update(raw_detections, frame_bgr, calibration, timestamp_s)
