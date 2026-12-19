"""Configuration schema and runtime device resolution for Goodminton."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


def resolve_torch_device(preferred: str = "auto") -> str:
    """Select the best available compute device ('mps', 'cuda', or 'cpu')."""
    if preferred != "auto":
        return preferred
    try:
        import torch

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


class PipelineConfig(BaseModel):
    """Central configuration for local execution with cloud-ready knobs."""

    device: Literal["auto", "mps", "cuda", "cpu"] = "auto"
    model_cache_dir: Path = Field(
        default_factory=lambda: Path.home() / ".cache" / "goodminton" / "models"
    )
    storage_root: str = "."

    # Player detection & court filtering (doubles-first)
    yolo_det_model: str = "yolo11m.pt"
    yolo_model: str = "yolo11s-pose.pt"
    enable_pose: bool = True
    player_conf: float = 0.14
    player_iou: float = 0.78
    player_imgsz: int = 960
    player_far_imgsz: int = 960
    player_batch_size: int = 16
    court_runoff_x_m: float = 0.95
    court_runoff_y_m: float = 1.2
    max_players_per_side: int = 2
    match_type: Literal["auto", "singles", "doubles"] = "auto"
    player_max_occlusion_frames: int = 90
    player_smooth_window: int = 9
    player_hampel_window: int = 7
    player_max_speed_mps: float = 6.0
    player_kinematic_sigma_px: float = 3.5
    player_kinematic_sigma_acc: float = 6.5
    player_names: dict[str, str] = Field(default_factory=dict)

    # Video sampling
    sample_fps: float | None = 25.0

    # Shuttle tracking (TrackNetV3 ONNX)
    shuttle_backend: Literal["tracknetv3", "motion", "none"] = "tracknetv3"
    tracknet_preprocess: Literal["native_16x9", "two_band", "letterbox"] = "native_16x9"
    tracknet_conf_threshold: float = 0.42
    tracknet_batch_stride: int = 8

    # Video rendering
    video_encoder: Literal["auto", "videotoolbox", "nvenc", "libx264"] = "auto"
    court_overlay_alpha: float = 0.18
    generate_heatmap: bool = True
    show_minimap_shuttle: bool = False

    # Audio hit detection
    audio_sample_rate: int = 48000
    audio_bandpass_low_hz: float = 1500.0
    audio_bandpass_high_hz: float = 8000.0
    audio_min_hit_gap_s: float = 0.22
    audio_peak_prominence: float = 2.5

    # Hit fusion & 3D speed
    hit_audio_window_s: float = 0.14
    hit_dedup_window_s: float = 0.25
    shuttle_terminal_velocity_mps: float = 6.7

    # Rally FSM & scoring
    enable_scoring: bool = False
    rally_min_duration_s: float = 1.2
    rally_min_hits: int = 2
    rally_gap_end_s: float = 2.2
    score_refiner: Literal["none"] = "none"

    # Active playtime segmentation (independent of experimental scoring)
    enable_playtime: bool = True
    playtime_bin_s: float = 0.2
    playtime_min_segment_s: float = 1.5
    playtime_min_idle_gap_s: float = 1.8
    playtime_heatmap_only: bool = True
