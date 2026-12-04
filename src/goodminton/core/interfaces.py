"""Pluggable backend interfaces for local execution and future cloud extension."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from goodminton.core.types import (
    CalibrationData,
    FramePlayers,
    PlayerDetection,
    PointEvent,
    RallySegment,
    ShuttlePoint,
    VideoMetadata,
)


@runtime_checkable
class StorageBackend(Protocol):
    """Abstract file/artifact storage backend (local FS, GCS, S3)."""

    def read_bytes(self, key: str) -> bytes: ...

    def write_bytes(self, key: str, data: bytes) -> str: ...

    def exists(self, key: str) -> bool: ...

    def local_path(self, key: str) -> Path: ...


@runtime_checkable
class PlayerDetectorBackend(Protocol):
    """Detects and tracks on-court players with pose keypoints."""

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        timestamp_s: float,
        calibration: CalibrationData,
    ) -> list[PlayerDetection]: ...

    def reset(self) -> None: ...


@runtime_checkable
class ShuttleTrackerBackend(Protocol):
    """Tracks shuttlecock across a video stream or frame sequence."""

    def track_video(
        self,
        video_path: str | Path,
        metadata: VideoMetadata,
        median_bg_bgr: np.ndarray,
        calibration: CalibrationData | None = None,
        start_s: float = 0.0,
        duration_s: float | None = None,
    ) -> list[ShuttlePoint]: ...


@runtime_checkable
class ScoreRefinerBackend(Protocol):
    """Optional auxiliary refiner (e.g. cloud VLM) for ambiguous rally outcomes."""

    def refine_points(
        self,
        video_path: str | Path,
        rallies: list[RallySegment],
        points: list[PointEvent],
        frame_players: list[FramePlayers],
    ) -> list[PointEvent]: ...
