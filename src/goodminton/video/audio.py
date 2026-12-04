"""Audio extraction and acoustic racket-hit onset detection."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from goodminton.core.types import AudioHit


def extract_audio_pcm(
    video_path: str | Path,
    sr: int = 48000,
    start_s: float = 0.0,
    duration_s: float | None = None,
) -> np.ndarray:
    """Extract mono float32 PCM audio via ffmpeg."""
    cmd = ["ffmpeg", "-v", "error"]
    if start_s > 0:
        cmd.extend(["-ss", f"{start_s:.6f}"])
    cmd.extend(["-i", str(video_path)])
    if duration_s is not None:
        cmd.extend(["-t", f"{duration_s:.6f}"])
    cmd.extend(["-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"])

    proc = subprocess.run(cmd, capture_output=True, check=True)
    if not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def detect_audio_hits(
    pcm: np.ndarray,
    sr: int = 48000,
    start_s: float = 0.0,
    low_hz: float = 1500.0,
    high_hz: float = 8000.0,
    min_gap_s: float = 0.22,
    prominence_sigma: float = 2.5,
) -> list[AudioHit]:
    """Detect crisp badminton racket-impact transients from mono PCM audio."""
    if pcm.size < int(0.1 * sr):
        return []

    nyq = 0.5 * sr
    lo = max(50.0, min(low_hz, nyq * 0.9)) / nyq
    hi = max(lo + 0.05, min(high_hz, nyq * 0.95)) / nyq
    sos = butter(4, [lo, hi], btype="bandpass", output="sos")
    filtered = sosfiltfilt(sos, pcm.astype(np.float64))

    # 5 ms hop, 15 ms window RMS envelope
    hop = max(1, int(0.005 * sr))
    win = max(hop, int(0.015 * sr))
    sq = filtered * filtered
    kernel = np.ones(win, dtype=np.float64) / win
    energy = np.convolve(sq, kernel, mode="same")[::hop]
    rms = np.sqrt(np.maximum(energy, 0.0))

    # Positive first-difference flux emphasizes sharp racket-string transients
    diff = np.maximum(np.diff(rms, prepend=rms[0]), 0.0)
    onset = 0.5 * rms + 1.5 * diff

    # Smooth local noise floor with ~0.6s median filter
    bg_win = max(11, int(0.6 / (hop / sr)) | 1)
    pad = bg_win // 2
    padded = np.pad(onset, pad, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, bg_win)
    noise_floor = np.median(windows, axis=1)
    mad = np.median(np.abs(windows - noise_floor[:, None]), axis=1)

    global_med = float(np.median(onset))
    global_mad = float(np.median(np.abs(onset - global_med)))
    global_peak_floor = max(global_med + 5.0 * 1.4826 * global_mad, 0.04 * float(np.percentile(onset, 99.5)))
    local_scale = np.maximum(1.4826 * mad, 1.4826 * global_mad + 1e-6)

    snr = (onset - noise_floor) / local_scale
    min_distance = max(1, int(min_gap_s / (hop / sr)))
    peaks, _ = find_peaks(
        snr,
        height=max(3.5, prominence_sigma),
        prominence=prominence_sigma,
        distance=min_distance,
    )

    # Suppress tiny filter-edge artifacts & sub-noise peaks
    edge_guard = max(2, int(0.015 / (hop / sr)))
    peaks = [int(p) for p in peaks if edge_guard <= p < (len(onset) - edge_guard) and onset[p] >= global_peak_floor]

    hits: list[AudioHit] = []
    for p in peaks:
        t = start_s + (p * hop) / sr
        hits.append(
            AudioHit(
                timestamp_s=round(float(t), 4),
                strength=round(float(onset[p]), 5),
                snr=round(float(snr[p]), 2),
            )
        )
    return hits
