"""Core data schemas for the Goodminton analysis pipeline."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


TeamSide = Literal["near", "far"]
MatchType = Literal["singles", "doubles"]
RallyOutcome = Literal["in_bounds", "out_of_bounds", "net_fault", "unknown"]


class VideoMetadata(BaseModel):
    """Metadata describing an upright decoded video stream."""

    path: str
    width: int
    height: int
    coded_width: int
    coded_height: int
    rotation: int = 0
    fps: float
    duration_s: float
    nb_frames: int
    has_audio: bool = True
    audio_sample_rate: int | None = None
    video_bit_rate: int | None = None
    audio_bit_rate: int | None = None
    video_codec: str | None = None
    pix_fmt: str | None = None


class CalibrationData(BaseModel):
    """Camera calibration parameters and 2D/3D BWF court correspondences."""

    image_width: int
    image_height: int
    camera_matrix: list[list[float]]  # 3x3 K
    dist_coeffs: list[float]  # [k1, k2, p1, p2, k3]
    rvec: list[float]  # 3-vector Rodrigues
    tvec: list[float]  # 3-vector translation (meters)
    homography_court_to_img: list[list[float]] | None = None  # 3x3 H (Z=0 -> undistorted or raw)
    keypoints_2d: dict[str, tuple[float, float]] = Field(default_factory=dict)
    reprojection_error_px: float = 0.0
    per_point_errors_px: dict[str, float] = Field(default_factory=dict)
    method: str = "manual"


class PlayerDetection(BaseModel):
    """Single detected/tracked player on a single frame."""

    track_id: int
    team: TeamSide
    slot_label: str  # e.g., "Near-1", "Near-2", "Far-1", "Far-2"
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    keypoints_xyc: list[tuple[float, float, float]] = Field(default_factory=list)  # 17 COCO
    court_xy: tuple[float, float]
    speed_mps: float = 0.0
    wrist_height_m: float | None = None
    is_occluded: bool = False


class FramePlayers(BaseModel):
    """All filtered on-court players for a frame."""

    frame_idx: int
    timestamp_s: float
    players: list[PlayerDetection] = Field(default_factory=list)


class ShuttlePoint(BaseModel):
    """Single frame shuttlecock detection in pixel coordinates and optional 3D court coords."""

    frame_idx: int
    timestamp_s: float
    x: float | None = None
    y: float | None = None
    confidence: float = 0.0
    visible: bool = False
    interpolated: bool = False
    corridor_rescued: bool = False
    court_xy: tuple[float, float] | None = None
    height_m: float | None = None


class AudioHit(BaseModel):
    """Detected acoustic racket-impact onset."""

    timestamp_s: float
    strength: float
    snr: float = 0.0


class HitEvent(BaseModel):
    """Fused audio-visual racket-hit event."""

    hit_idx: int
    frame_idx: int
    timestamp_s: float
    hitter_side: TeamSide | None = None
    hitter_slot: str | None = None
    shuttle_xy: tuple[float, float] | None = None
    hit_pos_3d: tuple[float, float, float] | None = None
    audio_matched: bool = False
    audio_strength: float = 0.0
    confidence: float = 0.0


class ShotMetrics(BaseModel):
    """Estimated 3D kinematics and speed for one shot between hits."""

    shot_idx: int
    rally_idx: int
    start_frame: int
    end_frame: int
    start_s: float
    end_s: float
    hitter_side: TeamSide | None = None
    hitter_slot: str | None = None
    launch_speed_kmh: float | None = None
    avg_speed_kmh: float | None = None
    max_height_m: float | None = None
    start_pos_3d: tuple[float, float, float] | None = None
    end_pos_3d: tuple[float, float, float] | None = None
    landing_xy: tuple[float, float] | None = None
    reproj_error_px: float | None = None
    method: str = "tier1_avg"
    confidence: float = 0.0


class RallySegment(BaseModel):
    """Segmented rally with shot statistics."""

    rally_idx: int
    start_frame: int
    end_frame: int
    start_s: float
    end_s: float
    duration_s: float
    shot_count: int
    serving_side: TeamSide | None = None
    max_speed_kmh: float | None = None
    avg_speed_kmh: float | None = None
    shots: list[ShotMetrics] = Field(default_factory=list)


class PlaytimeSegment(BaseModel):
    """Detected active-play interval excluding idle breaks between rallies."""

    segment_idx: int
    start_s: float
    end_s: float
    duration_s: float
    start_frame: int
    end_frame: int
    audio_hit_count: int = 0
    peak_player_speed_mps: float = 0.0
    shuttle_visible_ratio: float = 0.0
    confidence: float = 0.0


class PointEvent(BaseModel):
    """Point attribution and running doubles scoreboard after a rally."""

    rally_idx: int
    winner_side: TeamSide | None = None
    serving_side: TeamSide | None = None
    next_serving_side: TeamSide | None = None
    outcome: RallyOutcome = "unknown"
    last_hitter_side: TeamSide | None = None
    landing_xy: tuple[float, float] | None = None
    near_score: int = 0
    far_score: int = 0
    confidence: float = 0.0
    needs_review: bool = False
    reason: str = ""


class MatchAnalysis(BaseModel):
    """Complete structured output of a Goodminton video analysis run."""

    video: VideoMetadata
    calibration: CalibrationData
    match_type: MatchType = "doubles"
    rally_count: int
    final_score_near: int
    final_score_far: int
    peak_shuttle_speed_kmh: float | None = None
    avg_shuttle_speed_kmh: float | None = None
    rallies: list[RallySegment] = Field(default_factory=list)
    points: list[PointEvent] = Field(default_factory=list)
    hits: list[HitEvent] = Field(default_factory=list)
    audio_hits: list[AudioHit] = Field(default_factory=list)
    shuttle_track: list[ShuttlePoint] = Field(default_factory=list)
    frame_players: list[FramePlayers] = Field(default_factory=list)
    player_names: dict[str, str] = Field(default_factory=dict)
    playtime_segments: list[PlaytimeSegment] = Field(default_factory=list)
    total_playtime_s: float = 0.0
    total_idle_s: float = 0.0
    playtime_ratio: float = 0.0
    playtime_method: str = ""
