"""Rotation-aware video probing, frame streaming, median background, and clipping."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from goodminton.core.types import VideoMetadata


def _parse_fraction(val: str | None) -> float:
    if not val or val == "0/0":
        return 0.0
    if "/" in val:
        num, den = val.split("/", 1)
        den_f = float(den)
        return float(num) / den_f if den_f != 0 else 0.0
    return float(val)


def _extract_rotation(video_stream: dict) -> int:
    for side_data in video_stream.get("side_data_list", []):
        if "rotation" in side_data:
            return int(round(float(side_data["rotation"])))
    tags = video_stream.get("tags", {})
    if "rotate" in tags:
        return int(round(float(tags["rotate"])))
    return 0


def _parse_optional_int(val: object) -> int | None:
    if val is None or val == "":
        return None
    try:
        parsed = int(round(float(val)))
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def probe_video(video_path: str | Path) -> VideoMetadata:
    """Inspect video metadata with ffprobe and compute upright display dimensions."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout)

    streams = info.get("streams", [])
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    v_stream = next(
        (s for s in video_streams if not s.get("disposition", {}).get("attached_pic")),
        video_streams[0] if video_streams else None,
    )
    if v_stream is None:
        raise ValueError(f"No video stream found in {path}")
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    coded_w = int(v_stream["width"])
    coded_h = int(v_stream["height"])
    rotation = _extract_rotation(v_stream)
    if abs(rotation) in (90, 270):
        width, height = coded_h, coded_w
    else:
        width, height = coded_w, coded_h

    fps = _parse_fraction(v_stream.get("avg_frame_rate")) or _parse_fraction(
        v_stream.get("r_frame_rate")
    )
    if fps <= 0:
        fps = 30.0

    duration_s = float(
        v_stream.get("duration") or info.get("format", {}).get("duration") or 0.0
    )
    nb_frames_raw = v_stream.get("nb_frames")
    nb_frames = int(nb_frames_raw) if nb_frames_raw else int(round(duration_s * fps))

    audio_bit_rate = _parse_optional_int(a_stream.get("bit_rate")) if a_stream else None
    video_bit_rate = _parse_optional_int(v_stream.get("bit_rate"))
    if video_bit_rate is None:
        fmt_bit_rate = _parse_optional_int(info.get("format", {}).get("bit_rate"))
        if fmt_bit_rate is not None:
            est = fmt_bit_rate - (audio_bit_rate or 0)
            if est > 0:
                video_bit_rate = est

    return VideoMetadata(
        path=str(path),
        width=width,
        height=height,
        coded_width=coded_w,
        coded_height=coded_h,
        rotation=rotation,
        fps=fps,
        duration_s=duration_s,
        nb_frames=nb_frames,
        has_audio=a_stream is not None,
        audio_sample_rate=int(a_stream["sample_rate"]) if a_stream and "sample_rate" in a_stream else None,
        video_bit_rate=video_bit_rate,
        audio_bit_rate=audio_bit_rate,
        video_codec=v_stream.get("codec_name"),
        pix_fmt=v_stream.get("pix_fmt"),
    )


def resolve_effective_fps(
    source_fps: float,
    sample_fps: float | None,
    tolerance: float = 0.05,
) -> tuple[float, bool]:
    """Return `(effective_fps, use_sample_fps)`, capping only when source exceeds `sample_fps`."""
    fps = float(source_fps) if source_fps > 0 else 30.0
    if sample_fps is not None and sample_fps > 0 and sample_fps < (fps - tolerance):
        return float(sample_fps), True
    return fps, False


class VideoReader:
    """Streams upright 8-bit BGR frames via ffmpeg (auto-rotates and converts 10-bit)."""

    def __init__(
        self,
        video_path: str | Path,
        start_s: float = 0.0,
        duration_s: float | None = None,
        metadata: VideoMetadata | None = None,
        sample_fps: float | None = None,
    ) -> None:
        self.path = Path(video_path)
        self.start_s = float(start_s)
        self.duration_s = duration_s
        self.metadata = metadata or probe_video(self.path)
        self.sample_fps = sample_fps
        self._proc: subprocess.Popen[bytes] | None = None

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        w, h = self.metadata.width, self.metadata.height
        frame_bytes = w * h * 3

        eff_fps, use_sample_fps = resolve_effective_fps(self.metadata.fps, self.sample_fps)

        cmd = ["ffmpeg", "-v", "error"]
        if self.start_s > 0:
            cmd.extend(["-ss", f"{self.start_s:.6f}"])
        cmd.extend(["-i", str(self.path)])
        if self.duration_s is not None:
            cmd.extend(["-t", f"{self.duration_s:.6f}"])
        if use_sample_fps:
            cmd.extend(["-vf", f"fps={eff_fps:.6f}"])
        cmd.extend(["-f", "rawvideo", "-pix_fmt", "bgr24", "-"])

        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert self._proc.stdout is not None

        idx = 0
        try:
            while True:
                buf = self._proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                frame = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3)).copy()
                timestamp_s = self.start_s + (idx / eff_fps)
                yield idx, timestamp_s, frame
                idx += 1
        finally:
            self.close()

    def close(self) -> None:
        if self._proc is not None:
            if self._proc.stdout:
                self._proc.stdout.close()
            if self._proc.stderr:
                self._proc.stderr.close()
            if self._proc.poll() is None:
                self._proc.terminate()
            self._proc.wait()
            self._proc = None

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def read_frame_at(
    video_path: str | Path,
    time_s: float = 0.0,
    metadata: VideoMetadata | None = None,
) -> np.ndarray:
    """Fast-seek and decode a single upright BGR frame at `time_s`."""
    meta = metadata or probe_video(video_path)
    w, h = meta.width, meta.height
    frame_bytes = w * h * 3
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{max(0.0, time_s):.6f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    if len(proc.stdout) < frame_bytes:
        raise RuntimeError(f"Failed to decode frame at {time_s}s from {video_path}")
    return np.frombuffer(proc.stdout[:frame_bytes], dtype=np.uint8).reshape((h, w, 3)).copy()


def sample_video_frames(
    video_path: str | Path,
    num_samples: int = 21,
    start_s: float = 0.0,
    duration_s: float | None = None,
    metadata: VideoMetadata | None = None,
) -> list[np.ndarray]:
    """Decode evenly spaced upright BGR frames across `[start_s, start_s + span]`."""
    meta = metadata or probe_video(video_path)
    total_dur = max(0.1, meta.duration_s - start_s)
    span = min(duration_s, total_dur) if duration_s is not None else total_dur
    # Avoid very first/last half-second where codecs may drop frames
    t0 = start_s + min(0.25, span * 0.05)
    t1 = start_s + max(0.3, span - min(0.25, span * 0.05))
    if t1 <= t0:
        return [read_frame_at(video_path, start_s, meta)]

    times = np.linspace(t0, t1, max(3, num_samples))
    frames: list[np.ndarray] = []
    for t in times:
        try:
            frames.append(read_frame_at(video_path, float(t), meta))
        except RuntimeError:
            continue
    if not frames:
        raise RuntimeError(f"Could not decode any sample frames from {video_path}")
    return frames


def extract_median_frame(
    video_path: str | Path,
    num_samples: int = 21,
    start_s: float = 0.0,
    duration_s: float | None = None,
    metadata: VideoMetadata | None = None,
) -> np.ndarray:
    """Compute a temporal median background frame to remove moving players."""
    frames = sample_video_frames(
        video_path,
        num_samples=num_samples,
        start_s=start_s,
        duration_s=duration_s,
        metadata=metadata,
    )
    return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)


def extract_clip(
    input_path: str | Path,
    output_path: str | Path,
    start_s: float,
    duration_s: float,
) -> Path:
    """Extract a clip preserving video rotation and audio."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-ss",
        f"{start_s:.6f}",
        "-i",
        str(input_path),
        "-t",
        f"{duration_s:.6f}",
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-c",
        "copy",
        "-avoid_negative_ts",
        "make_zero",
        str(out),
    ]
    subprocess.run(cmd, check=True)
    return out
