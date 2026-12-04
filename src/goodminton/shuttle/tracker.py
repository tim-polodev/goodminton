"""Shuttlecock tracking using TrackNetV3 (ONNX) with 9:16-safe preprocessing."""

from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from goodminton.calibration.geometry import project_3d_to_pixel
from goodminton.core.types import CalibrationData, ShuttlePoint, VideoMetadata
from goodminton.video.reader import VideoReader

TRACKNETV3_ONNX_URL = (
    "https://huggingface.co/jinergenkai/badminton-analysis-web/resolve/main/tracknet3_fp32.onnx"
)
TN_W = 512
TN_H = 288
TN_SEQ = 8


def ensure_tracknetv3_weights(cache_dir: Path) -> Path:
    """Download tracknet3_fp32.onnx to local cache if missing."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / "tracknet3_fp32.onnx"
    if target.exists() and target.stat().st_size > 1_000_000:
        return target
    tmp = cache_dir / "tracknet3_fp32.onnx.part"
    with urllib.request.urlopen(TRACKNETV3_ONNX_URL, timeout=120) as resp, tmp.open("wb") as f:
        shutil.copyfileobj(resp, f)
    tmp.replace(target)
    return target


def _compute_active_roi(
    w: int, h: int, calibration: CalibrationData | None
) -> tuple[int, int, int, int]:
    """Return (x0, y0, x1, y1) encompassing the court and high-clear flight corridor."""
    if calibration is None:
        if h > w:
            return 0, int(0.08 * h), w, int(0.92 * h)
        return 0, 0, w, h

    probe_3d = np.array(
        [
            [-0.8, -0.5, 0.0],
            [6.9, -0.5, 0.0],
            [-0.8, 13.8, 0.0],
            [6.9, 13.8, 0.0],
            [-0.5, 2.0, 6.8],
            [6.6, 2.0, 6.8],
            [-0.5, 11.5, 7.5],
            [6.6, 11.5, 7.5],
        ],
        dtype=np.float64,
    )
    pts = project_3d_to_pixel(calibration, probe_3d)
    x0 = max(0, int(np.floor(np.min(pts[:, 0]))) - 30)
    x1 = min(w, int(np.ceil(np.max(pts[:, 0]))) + 30)
    y0 = max(0, int(np.floor(np.min(pts[:, 1]))) - 40)
    y1 = min(h, int(np.ceil(np.max(pts[:, 1]))) + 30)
    if (x1 - x0) < int(0.45 * w) or (y1 - y0) < int(0.35 * h):
        return 0, int(0.08 * h) if h > w else 0, w, int(0.92 * h) if h > w else h
    return x0, y0, x1, y1


def _build_crop_bands(
    roi: tuple[int, int, int, int], mode: str
) -> list[tuple[int, int, int, int]]:
    """Build crop bands for TrackNetV3: native 16:9 3-band (portrait), two_band, or letterbox."""
    x0, y0, x1, y1 = roi
    rw = x1 - x0
    rh = y1 - y0
    if rh <= int(rw * 0.72) or mode == "letterbox":
        return [roi]

    if mode == "native_16x9":
        band_h = min(rh, int(round(rw * (TN_H / TN_W))))
        flight_top = max(y0, y0 + int(round(0.08 * rh)))
        flight_bot = min(y1, y0 + int(round(0.82 * rh)))
        if flight_bot - flight_top < band_h:
            flight_top = y0
            flight_bot = min(y1, y0 + band_h)
        if flight_bot - flight_top <= band_h + 20:
            return [(x0, flight_top, x1, min(y1, flight_top + band_h))]
        starts = np.linspace(flight_top, flight_bot - band_h, 3).round().astype(int)
        return [(x0, int(ys), x1, int(ys) + band_h) for ys in starts]

    # Legacy two_band mode
    band_h = min(rh, max(int(rw * (TN_H / TN_W) * 1.15), int(rh * 0.56)))
    upper = (x0, y0, x1, y0 + band_h)
    lower = (x0, y1 - band_h, x1, y1)
    if lower[1] <= upper[1] + 20:
        return [roi]
    return [upper, lower]


def _letterbox_patch(
    img_bgr: np.ndarray, band: tuple[int, int, int, int]
) -> tuple[np.ndarray, dict[str, float]]:
    """Crop `band`, letterbox into (TN_H, TN_W) RGB float32 [0, 1], return transform."""
    x0, y0, x1, y1 = band
    crop = img_bgr[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    scale = min(TN_W / cw, TN_H / ch)
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    pad_x = (TN_W - nw) // 2
    pad_y = (TN_H - nh) // 2
    canvas = np.zeros((TN_H, TN_W, 3), dtype=np.float32)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw, :] = rgb.astype(np.float32) * (1.0 / 255.0)
    # CHW
    chw = np.transpose(canvas, (2, 0, 1))
    meta = {
        "x0": float(x0),
        "y0": float(y0),
        "scale": float(scale),
        "pad_x": float(pad_x),
        "pad_y": float(pad_y),
    }
    return chw, meta


def _heatmap_to_full_coords(
    hm: np.ndarray, meta: dict[str, float], conf_thresh: float
) -> tuple[float | None, float | None, float]:
    """Decode single (TN_H, TN_W) heatmap into full-frame pixel coordinates."""
    hmap = hm.astype(np.float32)
    hmin, hmax = float(np.min(hmap)), float(np.max(hmap))
    if hmin < -0.05 or hmax > 1.05:
        hmap = 1.0 / (1.0 + np.exp(-np.clip(hmap, -20.0, 20.0)))

    flat_idx = int(np.argmax(hmap))
    vy, ux = divmod(flat_idx, TN_W)
    peak = float(hmap[vy, ux])
    if peak < conf_thresh:
        return None, None, peak

    # Sub-pixel centroid over a 5x5 neighborhood around peak
    x_a, x_b = max(0, ux - 2), min(TN_W, ux + 3)
    y_a, y_b = max(0, vy - 2), min(TN_H, vy + 3)
    patch = np.maximum(hmap[y_a:y_b, x_a:x_b] - conf_thresh * 0.5, 0.0)
    mass = float(np.sum(patch))
    if mass > 1e-6:
        yy, xx = np.mgrid[y_a:y_b, x_a:x_b]
        ux_sub = float(np.sum(xx * patch) / mass)
        vy_sub = float(np.sum(yy * patch) / mass)
    else:
        ux_sub, vy_sub = float(ux), float(vy)

    full_x = meta["x0"] + (ux_sub - meta["pad_x"]) / meta["scale"]
    full_y = meta["y0"] + (vy_sub - meta["pad_y"]) / meta["scale"]
    return full_x, full_y, peak


def _select_onnx_providers(
    avail: list[str], preferred_device: str = "auto"
) -> list[list[str]]:
    """Order ONNX Runtime execution provider fallback lists by preferred compute device."""
    pref = (preferred_device or "auto").lower()
    if pref == "cpu":
        return [["CPUExecutionProvider"]]

    candidates: list[list[str]] = []
    if pref in ("auto", "cuda") and "CUDAExecutionProvider" in avail:
        candidates.append(["CUDAExecutionProvider", "CPUExecutionProvider"])
    if pref in ("auto", "mps") and "CoreMLExecutionProvider" in avail:
        candidates.append(["CoreMLExecutionProvider", "CPUExecutionProvider"])
    candidates.append(["CPUExecutionProvider"])
    return candidates


class TrackNetV3OnnxTracker:
    """TrackNetV3 ONNX shuttlecock tracker with 32-channel padding and 9:16 band handling."""

    def __init__(
        self,
        model_cache_dir: Path,
        preprocess_mode: str = "native_16x9",
        conf_threshold: float = 0.35,
        device: str = "auto",
    ) -> None:
        self.model_cache_dir = model_cache_dir
        self.preprocess_mode = preprocess_mode
        self.conf_threshold = conf_threshold
        self.device = device
        self.active_provider: str = "uninitialized"
        self._session = None
        self._input_name: str = ""
        self._stream_key: tuple[int, int, str] | None = None
        self._bands: list[tuple[int, int, int, int]] = []
        self._bg_patches: list[tuple[np.ndarray, dict[str, float]]] = []
        self._last_vis_xy: tuple[float, float] | None = None
        self._last_vis_frame: int = -999

    def reset_stream(self) -> None:
        self._stream_key = None
        self._bands = []
        self._bg_patches = []
        self._last_vis_xy = None
        self._last_vis_frame = -999

    def _prepare_stream(
        self,
        median_bg_bgr: np.ndarray,
        calibration: CalibrationData | None,
    ) -> None:
        h, w = median_bg_bgr.shape[:2]
        key = (w, h, self.preprocess_mode)
        if self._stream_key == key and self._bg_patches:
            return
        roi = _compute_active_roi(w, h, calibration)
        self._bands = _build_crop_bands(roi, self.preprocess_mode)
        self._bg_patches = [_letterbox_patch(median_bg_bgr, b) for b in self._bands]
        self._stream_key = key
        self._last_vis_xy = None
        self._last_vis_frame = -999

    def _ensure_session(self):
        if self._session is not None:
            return self._session
        import onnxruntime as ort

        weights_path = ensure_tracknetv3_weights(self.model_cache_dir)
        avail = ort.get_available_providers()
        pref = (self.device or "auto").lower()
        if "CUDAExecutionProvider" in avail and pref in ("auto", "cuda"):
            if hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except Exception:
                    pass

        for providers in _select_onnx_providers(avail, self.device):
            if providers[0] != "CPUExecutionProvider":
                try:
                    sess = ort.InferenceSession(str(weights_path), providers=providers)
                    dummy = np.zeros((1, 32, TN_H, TN_W), dtype=np.float32)
                    in_name = sess.get_inputs()[0].name
                    out = sess.run(None, {in_name: dummy})[0]
                    if np.all(np.isfinite(out)):
                        self._session = sess
                        self._input_name = in_name
                        active = sess.get_providers()
                        self.active_provider = active[0] if active else providers[0]
                        return self._session
                except Exception:
                    continue
            else:
                self._session = ort.InferenceSession(
                    str(weights_path), providers=["CPUExecutionProvider"]
                )
                self._input_name = self._session.get_inputs()[0].name
                active = self._session.get_providers()
                self.active_provider = active[0] if active else "CPUExecutionProvider"
                return self._session

        self._session = ort.InferenceSession(
            str(weights_path), providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        active = self._session.get_providers()
        self.active_provider = active[0] if active else "CPUExecutionProvider"
        return self._session

    def ensure_ready(self) -> str:
        """Initialize the ONNX Runtime session and return the active execution provider name."""
        self._ensure_session()
        return self.active_provider

    def _infer_band_chunk(
        self, bg_chw: np.ndarray, frames_chw: list[np.ndarray]
    ) -> np.ndarray:
        """Run TrackNetV3 on up to 8 frames (pads tail if < 8) -> (n_frames, TN_H, TN_W)."""
        n = len(frames_chw)
        seq = list(frames_chw)
        while len(seq) < TN_SEQ:
            seq.append(frames_chw[-1])

        tensor = np.zeros((1, 32, TN_H, TN_W), dtype=np.float32)
        tensor[0, 0:3] = bg_chw
        for i in range(TN_SEQ):
            tensor[0, 3 + i * 3 : 3 + (i + 1) * 3] = seq[i]
        # Channels 27..31 remain zeros per TrackNetV3 ONNX model card

        sess = self._ensure_session()
        out = sess.run(None, {self._input_name: tensor})[0]  # (1, 8, TN_H, TN_W)
        return out[0, :n]

    def process_frames_chunk(
        self,
        frames_bgr: list[np.ndarray],
        frame_indices: list[int],
        timestamps_s: list[float],
        median_bg_bgr: np.ndarray,
        calibration: CalibrationData | None = None,
    ) -> list[ShuttlePoint]:
        """Run TrackNetV3 across an arbitrary list of consecutive frames (processed in chunks of 8)."""
        if not frames_bgr:
            return []
        self._prepare_stream(median_bg_bgr, calibration)
        results: list[ShuttlePoint] = []

        for start in range(0, len(frames_bgr), TN_SEQ):
            sub_frames = frames_bgr[start : start + TN_SEQ]
            sub_idx = frame_indices[start : start + TN_SEQ]
            sub_ts = timestamps_s[start : start + TN_SEQ]

            band_hms: list[np.ndarray] = []
            for bi, band in enumerate(self._bands):
                chws = [_letterbox_patch(f, band)[0] for f in sub_frames]
                band_hms.append(self._infer_band_chunk(self._bg_patches[bi][0], chws))

            for i, (f_idx, ts) in enumerate(zip(sub_idx, sub_ts)):
                best_score = -1.0
                best_conf = 0.0
                best_x: float | None = None
                best_y: float | None = None

                for bi in range(len(self._bands)):
                    px, py, conf = _heatmap_to_full_coords(
                        band_hms[bi][i], self._bg_patches[bi][1], self.conf_threshold
                    )
                    score = conf
                    if (
                        px is not None
                        and py is not None
                        and self._last_vis_xy is not None
                        and 1 <= (f_idx - self._last_vis_frame) <= 4
                    ):
                        dist = float(np.hypot(px - self._last_vis_xy[0], py - self._last_vis_xy[1]))
                        if dist <= 180.0:
                            score += 0.12
                    if score > best_score:
                        best_score = score
                        best_conf = conf
                        best_x, best_y = px, py

                visible = best_x is not None and best_y is not None
                if visible:
                    self._last_vis_xy = (float(best_x), float(best_y))  # type: ignore[arg-type]
                    self._last_vis_frame = f_idx

                results.append(
                    ShuttlePoint(
                        frame_idx=f_idx,
                        timestamp_s=round(ts, 4),
                        x=round(best_x, 2) if visible else None,
                        y=round(best_y, 2) if visible else None,
                        confidence=round(max(0.0, best_conf), 4),
                        visible=visible,
                    )
                )
        return results

    def track_video(
        self,
        video_path: str | Path,
        metadata: VideoMetadata,
        median_bg_bgr: np.ndarray,
        calibration: CalibrationData | None = None,
        start_s: float = 0.0,
        duration_s: float | None = None,
    ) -> list[ShuttlePoint]:
        self.reset_stream()
        results: list[ShuttlePoint] = []
        buf_frames: list[np.ndarray] = []
        buf_idx: list[int] = []
        buf_ts: list[float] = []

        with VideoReader(
            video_path, start_s=start_s, duration_s=duration_s, metadata=metadata
        ) as reader:
            for f_idx, ts, frame in reader:
                buf_frames.append(frame)
                buf_idx.append(f_idx)
                buf_ts.append(ts)
                if len(buf_frames) >= TN_SEQ:
                    results.extend(
                        self.process_frames_chunk(
                            buf_frames, buf_idx, buf_ts, median_bg_bgr, calibration
                        )
                    )
                    buf_frames.clear()
                    buf_idx.clear()
                    buf_ts.clear()
            if buf_frames:
                results.extend(
                    self.process_frames_chunk(
                        buf_frames, buf_idx, buf_ts, median_bg_bgr, calibration
                    )
                )
        return results


class MotionBlobShuttleTracker:
    """Fast background-subtraction blob tracker (offline fallback/testing)."""

    def track_video(
        self,
        video_path: str | Path,
        metadata: VideoMetadata,
        median_bg_bgr: np.ndarray,
        calibration: CalibrationData | None = None,
        start_s: float = 0.0,
        duration_s: float | None = None,
    ) -> list[ShuttlePoint]:
        roi = _compute_active_roi(metadata.width, metadata.height, calibration)
        x0, y0, x1, y1 = roi
        bg_gray = cv2.cvtColor(median_bg_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        prev_gray: np.ndarray | None = None
        results: list[ShuttlePoint] = []

        with VideoReader(
            video_path, start_s=start_s, duration_s=duration_s, metadata=metadata
        ) as reader:
            for f_idx, ts, frame in reader:
                gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
                if prev_gray is None:
                    prev_gray = gray
                    results.append(ShuttlePoint(frame_idx=f_idx, timestamp_s=round(ts, 4)))
                    continue

                diff_prev = cv2.absdiff(gray, prev_gray)
                diff_bg = cv2.absdiff(gray, bg_gray)
                motion = cv2.bitwise_and(
                    (diff_prev > 22).astype(np.uint8) * 255,
                    (diff_bg > 22).astype(np.uint8) * 255,
                )
                num_l, _, stats, cents = cv2.connectedComponentsWithStats(motion)
                best_pt = None
                best_score = 0.0
                for li in range(1, num_l):
                    area = int(stats[li, cv2.CC_STAT_AREA])
                    if 6 <= area <= 220:
                        cx, cy = cents[li]
                        mean_bright = float(gray[int(cy), int(cx)])
                        score = mean_bright / (1.0 + abs(area - 35.0) * 0.05)
                        if score > best_score:
                            best_score = score
                            best_pt = (float(x0 + cx), float(y0 + cy))

                prev_gray = gray
                if best_pt is not None and best_score > 60.0:
                    results.append(
                        ShuttlePoint(
                            frame_idx=f_idx,
                            timestamp_s=round(ts, 4),
                            x=round(best_pt[0], 2),
                            y=round(best_pt[1], 2),
                            confidence=min(1.0, round(best_score / 255.0, 3)),
                            visible=True,
                        )
                    )
                else:
                    results.append(ShuttlePoint(frame_idx=f_idx, timestamp_s=round(ts, 4)))
        return results
