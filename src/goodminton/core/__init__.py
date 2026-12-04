"""Core types, configuration, interfaces, and storage backends."""

from goodminton.core.config import PipelineConfig, resolve_torch_device
from goodminton.core.interfaces import (
    PlayerDetectorBackend,
    ScoreRefinerBackend,
    ShuttleTrackerBackend,
    StorageBackend,
)
from goodminton.core.storage import LocalStorageBackend, get_storage
from goodminton.core.types import (
    AudioHit,
    CalibrationData,
    FramePlayers,
    HitEvent,
    MatchAnalysis,
    PlayerDetection,
    PointEvent,
    RallySegment,
    ShotMetrics,
    ShuttlePoint,
    VideoMetadata,
)

__all__ = [
    "AudioHit",
    "CalibrationData",
    "FramePlayers",
    "HitEvent",
    "LocalStorageBackend",
    "MatchAnalysis",
    "PipelineConfig",
    "PlayerDetection",
    "PlayerDetectorBackend",
    "PointEvent",
    "RallySegment",
    "ScoreRefinerBackend",
    "ShotMetrics",
    "ShuttlePoint",
    "ShuttleTrackerBackend",
    "StorageBackend",
    "VideoMetadata",
    "get_storage",
    "resolve_torch_device",
]
