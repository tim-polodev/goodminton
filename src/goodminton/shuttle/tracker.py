"""Shuttlecock tracking using TrackNetV3 (ONNX) with 9:16-safe preprocessing."""

from __future__ import annotations

import hashlib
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
TRACKNETV3_ONNX_SHA256 = "c0a4248e4626cb14c90375d8304d710caff0ef039590db9e3f515908fb19c513"
TN_W = 512
TN_H = 288
TN_SEQ = 8


def _sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file using 1 MiB streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_tracknetv3_weights(cache_dir: Path, verify_checksum: bool = True) -> Path:
    """Download tracknet3_fp32.onnx to local cache if missing and verify SHA-256."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / "tracknet3_fp32.onnx"
    if target.exists() and target.stat().st_size > 1_000_000:
        if verify_checksum:
            actual = _sha256_file(target)
            if actual != TRACKNETV3_ONNX_SHA256:
                raise RuntimeError(
                    f"Cached {target} failed SHA-256 verification "
                    f"(expected {TRACKNETV3_ONNX_SHA256}, got {actual}). "
                    f"Delete {target} and re-run to re-download."
                )
        return target
    tmp = cache_dir / "tracknet3_fp32.onnx.part"
    hasher = hashlib.sha256()
    with urllib.request.urlopen(TRACKNETV3_ONNX_URL, timeout=120) as resp, tmp.open("wb") as f:
        while chunk := resp.read(1024 * 1024):
            hasher.update(chunk)
            f.write(chunk)
    if verify_checksum:
        actual = hasher.hexdigest()
        if actual != TRACKNETV3_ONNX_SHA256:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"Downloaded tracknet3_fp32.onnx failed SHA-256 verification "
                f"(expected {TRACKNETV3_ONNX_SHA256}, got {actual})."
            )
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


def _extract_heatmap_peaks(
    hm: np.ndarray,
    meta: dict[str, float],
    conf_thresh: float,
    max_peaks: int = 4,
    nms_radius: int = 10,
) -> list[tuple[float, float, float]]:
    """Decode up to `max_peaks` NMS-separated maxima >= `conf_thresh` into full-frame coords."""
    hmap = hm.astype(np.float32, copy=True)
    hmin, hmax = float(np.min(hmap)), float(np.max(hmap))
    if hmin < -0.05 or hmax > 1.05:
        hmap = 1.0 / (1.0 + np.exp(-np.clip(hmap, -20.0, 20.0)))

    peaks: list[tuple[float, float, float]] = []
    for _ in range(max_peaks):
        flat_idx = int(np.argmax(hmap))
        vy, ux = divmod(flat_idx, TN_W)
        peak = float(hmap[vy, ux])
        if peak < conf_thresh:
            break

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
        peaks.append((full_x, full_y, peak))

        nx0, nx1 = max(0, ux - nms_radius), min(TN_W, ux + nms_radius + 1)
        ny0, ny1 = max(0, vy - nms_radius), min(TN_H, vy + nms_radius + 1)
        hmap[ny0:ny1, nx0:nx1] = 0.0
    return peaks


def _heatmap_to_full_coords(
    hm: np.ndarray, meta: dict[str, float], conf_thresh: float
) -> tuple[float | None, float | None, float]:
    """Decode single (TN_H, TN_W) heatmap into full-frame pixel coordinates."""
    peaks = _extract_heatmap_peaks(hm, meta, conf_thresh, max_peaks=1)
    if not peaks:
        return None, None, 0.0
    return peaks[0]


def _patch_temporal_motion_p90(
    sub_frames: list[np.ndarray], idx: int, x: float, y: float, radius: int = 6
) -> float:
    """Measure local 90th-percentile pixel motion around `(x, y)` vs +/-2 frames in the chunk."""
    n = len(sub_frames)
    if n < 2:
        return 255.0

    cur_fr = sub_frames[idx]
    h, w = cur_fr.shape[:2]
    cx, cy = int(round(x)), int(round(y))
    x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
    y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0

    ref_indices: list[int] = []
    i_prev = max(0, idx - 2)
    i_next = min(n - 1, idx + 2)
    if i_prev != idx:
        ref_indices.append(i_prev)
    if i_next != idx and i_next not in ref_indices:
        ref_indices.append(i_next)
    if not ref_indices:
        ref_indices.append(0 if idx > 0 else n - 1)

    cur_patch = cur_fr[y0:y1, x0:x1].astype(np.int16)
    max_diff = np.zeros(cur_patch.shape[:2], dtype=np.int16)
    for r_i in ref_indices:
        ref_patch = sub_frames[r_i][y0:y1, x0:x1].astype(np.int16)
        d = np.max(np.abs(cur_patch - ref_patch), axis=2)
        max_diff = np.maximum(max_diff, d)
    return float(np.percentile(max_diff, 90))


def _patch_bg_brightness_p75(
    bg_gray: np.ndarray, x: float, y: float, radius: int = 8
) -> float:
    """Measure 75th-percentile median background intensity around `(x, y)`."""
    h, w = bg_gray.shape[:2]
    cx, cy = int(round(x)), int(round(y))
    x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
    y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(np.percentile(bg_gray[y0:y1, x0:x1], 75))


def _point_in_player_body_boxes(
    x: float,
    y: float,
    boxes: list[tuple[str, tuple[float, float, float, float]]],
) -> bool:
    """Check whether `(x, y)` lies inside a player's body/shorts/racket-handle/shoe region."""
    for team, (x1, y1, x2, y2) in boxes:
        bh = max(1.0, y2 - y1)
        if team == "near":
            if (x1 - 12.0) <= x <= (x2 + 12.0) and (y1 + 0.18 * bh) <= y <= (y2 + 12.0):
                return True
        else:
            if (x1 - 6.0) <= x <= (x2 + 6.0) and (y1 + 0.25 * bh) <= y <= (y2 + 6.0):
                return True
    return False


def _point_near_any_player_reach(
    x: float,
    y: float,
    boxes: list[tuple[str, tuple[float, float, float, float]]],
) -> bool:
    """Check whether `(x, y)` lies near any player's expanded reach box (for hit reversals)."""
    for _team, (x1, y1, x2, y2) in boxes:
        if (x1 - 60.0) <= x <= (x2 + 60.0) and (y1 - 90.0) <= y <= (y2 + 90.0):
            return True
    return False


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
        conf_threshold: float = 0.42,
        device: str = "auto",
        min_temporal_motion: float = 16.0,
        rescue_conf_threshold: float = 0.18,
        rescue_min_temporal_motion: float = 5.0,
        rescue_bg_luminance: float = 100.0,
        max_consecutive_rescued: int = 6,
    ) -> None:
        self.model_cache_dir = model_cache_dir
        self.preprocess_mode = preprocess_mode
        self.conf_threshold = conf_threshold
        self.device = device
        self.min_temporal_motion = min_temporal_motion
        self.rescue_conf_threshold = rescue_conf_threshold
        self.rescue_min_temporal_motion = rescue_min_temporal_motion
        self.rescue_bg_luminance = rescue_bg_luminance
        self.max_consecutive_rescued = max_consecutive_rescued
        self.active_provider: str = "uninitialized"
        self._session = None
        self._input_name: str = ""
        self._stream_key: tuple[int, int, str] | None = None
        self._bands: list[tuple[int, int, int, int]] = []
        self._bg_patches: list[tuple[np.ndarray, dict[str, float]]] = []
        self._bg_gray: np.ndarray | None = None
        self._last_vis_xy: tuple[float, float] | None = None
        self._last_vis_vel: tuple[float, float] | None = None
        self._last_vis_acc: tuple[float, float] | None = None
        self._last_vis_frame: int = -999
        self._last_vis_in_body: bool = False
        self._consecutive_smooth: int = 0
        self._consecutive_rescued: int = 0

    def reset_stream(self) -> None:
        self._stream_key = None
        self._bands = []
        self._bg_patches = []
        self._bg_gray = None
        self._last_vis_xy = None
        self._last_vis_vel = None
        self._last_vis_acc = None
        self._last_vis_frame = -999
        self._last_vis_in_body = False
        self._consecutive_smooth = 0
        self._consecutive_rescued = 0

    def _prepare_stream(
        self,
        median_bg_bgr: np.ndarray,
        calibration: CalibrationData | None,
    ) -> None:
        h, w = median_bg_bgr.shape[:2]
        key = (w, h, self.preprocess_mode)
        if self._stream_key == key and self._bg_patches and self._bg_gray is not None:
            return
        roi = _compute_active_roi(w, h, calibration)
        self._bands = _build_crop_bands(roi, self.preprocess_mode)
        self._bg_patches = [_letterbox_patch(median_bg_bgr, b) for b in self._bands]
        self._bg_gray = cv2.cvtColor(median_bg_bgr, cv2.COLOR_BGR2GRAY)
        self._stream_key = key
        self._last_vis_xy = None
        self._last_vis_vel = None
        self._last_vis_acc = None
        self._last_vis_frame = -999
        self._last_vis_in_body = False
        self._consecutive_smooth = 0
        self._consecutive_rescued = 0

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
        player_boxes: list[list[tuple[str, tuple[float, float, float, float]]]] | None = None,
    ) -> list[ShuttlePoint]:
        """Run TrackNetV3 across consecutive frames with multi-peak temporal motion & body suppression."""
        if not frames_bgr:
            return []
        self._prepare_stream(median_bg_bgr, calibration)
        results: list[ShuttlePoint] = []

        for start in range(0, len(frames_bgr), TN_SEQ):
            sub_frames = frames_bgr[start : start + TN_SEQ]
            sub_idx = frame_indices[start : start + TN_SEQ]
            sub_ts = timestamps_s[start : start + TN_SEQ]
            sub_boxes = player_boxes[start : start + TN_SEQ] if player_boxes is not None else None

            band_hms: list[np.ndarray] = []
            for bi, band in enumerate(self._bands):
                chws = [_letterbox_patch(f, band)[0] for f in sub_frames]
                band_hms.append(self._infer_band_chunk(self._bg_patches[bi][0], chws))

            for i, (f_idx, ts) in enumerate(zip(sub_idx, sub_ts)):
                frame_boxes = sub_boxes[i] if sub_boxes is not None and i < len(sub_boxes) else []
                best_score = -1.0
                best_conf = 0.0
                best_x: float | None = None
                best_y: float | None = None
                best_in_body = False
                best_rescued = False

                dt_prev = f_idx - self._last_vis_frame
                if self._last_vis_xy is not None and 1 <= dt_prev <= 8:
                    if self._last_vis_vel is not None:
                        if self._last_vis_acc is not None and dt_prev <= 6:
                            pred_x = (
                                self._last_vis_xy[0]
                                + self._last_vis_vel[0] * dt_prev
                                + 0.5 * self._last_vis_acc[0] * (dt_prev * dt_prev)
                            )
                            pred_y = (
                                self._last_vis_xy[1]
                                + self._last_vis_vel[1] * dt_prev
                                + 0.5 * self._last_vis_acc[1] * (dt_prev * dt_prev)
                            )
                        elif dt_prev <= 5:
                            pred_x = self._last_vis_xy[0] + self._last_vis_vel[0] * dt_prev
                            pred_y = self._last_vis_xy[1] + self._last_vis_vel[1] * dt_prev
                        else:
                            pred_x = pred_y = None  # type: ignore[assignment]
                    elif dt_prev <= 4:
                        pred_x, pred_y = self._last_vis_xy
                    else:
                        pred_x = pred_y = None  # type: ignore[assignment]
                else:
                    pred_x = pred_y = None  # type: ignore[assignment]

                # Pass 1: standard high-confidence + temporal motion selection
                for bi in range(len(self._bands)):
                    peaks = _extract_heatmap_peaks(
                        band_hms[bi][i],
                        self._bg_patches[bi][1],
                        self.conf_threshold,
                        max_peaks=4,
                    )
                    for px, py, conf in peaks:
                        if (
                            self.min_temporal_motion > 0.0
                            and _patch_temporal_motion_p90(sub_frames, i, px, py)
                            < self.min_temporal_motion
                        ):
                            continue

                        score = conf
                        in_body = bool(frame_boxes) and _point_in_player_body_boxes(
                            px, py, frame_boxes
                        )
                        if in_body:
                            near_open_air_pred = (
                                pred_x is not None
                                and dt_prev <= 2
                                and not self._last_vis_in_body
                                and float(np.hypot(px - pred_x, py - pred_y)) <= 55.0
                            )
                            if conf < 0.52 and not near_open_air_pred:
                                continue
                            score -= 0.22

                        if pred_x is not None:
                            pred_dist = float(np.hypot(px - pred_x, py - pred_y))
                            if self._consecutive_smooth >= 2 and pred_dist <= 75.0:
                                score += 0.25
                            elif pred_dist <= 140.0:
                                score += 0.15
                            if (
                                self._consecutive_smooth >= 2
                                and dt_prev <= 2
                                and pred_dist > 120.0
                                and not _point_near_any_player_reach(px, py, frame_boxes)
                            ):
                                score -= 0.18

                        if score > best_score:
                            best_score = score
                            best_conf = conf
                            best_x, best_y = px, py
                            best_in_body = in_body

                # Pass 2: corridor-guided weak-peak rescue over bright background
                if (
                    best_x is None
                    and self._consecutive_smooth >= 2
                    and self._consecutive_rescued < self.max_consecutive_rescued
                    and pred_x is not None
                    and pred_y is not None
                    and 1 <= dt_prev <= 6
                    and self._bg_gray is not None
                    and _patch_bg_brightness_p75(self._bg_gray, pred_x, pred_y)
                    >= self.rescue_bg_luminance
                ):
                    corridor_r = min(48.0, 22.0 + 6.0 * dt_prev)
                    best_rescue_cost = 1e9
                    for bi in range(len(self._bands)):
                        weak_peaks = _extract_heatmap_peaks(
                            band_hms[bi][i],
                            self._bg_patches[bi][1],
                            self.rescue_conf_threshold,
                            max_peaks=6,
                        )
                        for px, py, conf in weak_peaks:
                            dist = float(np.hypot(px - pred_x, py - pred_y))
                            if dist > corridor_r:
                                continue
                            if frame_boxes and _point_in_player_body_boxes(px, py, frame_boxes):
                                continue
                            if (
                                self.rescue_min_temporal_motion > 0.0
                                and _patch_temporal_motion_p90(sub_frames, i, px, py)
                                < self.rescue_min_temporal_motion
                            ):
                                continue
                            if (
                                _patch_bg_brightness_p75(self._bg_gray, px, py)
                                < self.rescue_bg_luminance
                            ):
                                continue
                            cost = dist - 25.0 * conf
                            if cost < best_rescue_cost:
                                best_rescue_cost = cost
                                best_conf = conf
                                best_x, best_y = px, py
                                best_in_body = False
                                best_rescued = True

                visible = best_x is not None and best_y is not None
                if visible:
                    assert best_x is not None and best_y is not None
                    if (
                        pred_x is not None
                        and dt_prev <= 3
                        and float(np.hypot(best_x - pred_x, best_y - pred_y)) <= 75.0
                    ):
                        self._consecutive_smooth += 1
                    else:
                        self._consecutive_smooth = 1
                    self._consecutive_rescued = (
                        self._consecutive_rescued + 1 if best_rescued else 0
                    )
                    if self._last_vis_xy is not None and 1 <= dt_prev <= 3:
                        step = float(
                            np.hypot(best_x - self._last_vis_xy[0], best_y - self._last_vis_xy[1])
                        )
                        if step <= 165.0 * dt_prev:
                            new_vx = (best_x - self._last_vis_xy[0]) / dt_prev
                            new_vy = (best_y - self._last_vis_xy[1]) / dt_prev
                            old_vel = self._last_vis_vel
                            if old_vel is not None:
                                ax = (new_vx - old_vel[0]) / dt_prev
                                ay = float(np.clip((new_vy - old_vel[1]) / dt_prev, -2.0, 6.0))
                                an = float(np.hypot(ax, ay))
                                if an > 10.0:
                                    ax *= 10.0 / an
                                    ay *= 10.0 / an
                                self._last_vis_acc = (ax, ay)
                            else:
                                self._last_vis_acc = None
                            self._last_vis_vel = (new_vx, new_vy)
                        else:
                            self._last_vis_vel = None
                            self._last_vis_acc = None
                    else:
                        self._last_vis_vel = None
                        self._last_vis_acc = None
                    self._last_vis_xy = (float(best_x), float(best_y))
                    self._last_vis_frame = f_idx
                    self._last_vis_in_body = best_in_body

                results.append(
                    ShuttlePoint(
                        frame_idx=f_idx,
                        timestamp_s=round(ts, 4),
                        x=round(best_x, 2) if visible else None,
                        y=round(best_y, 2) if visible else None,
                        confidence=round(max(0.0, best_conf), 4),
                        visible=visible,
                        corridor_rescued=best_rescued,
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
