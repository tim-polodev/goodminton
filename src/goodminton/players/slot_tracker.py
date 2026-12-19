"""Persistent 4-slot doubles tracker with HSV appearance re-ID, swap repair, and smoothing."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve

from goodminton.calibration.court_model import (
    COURT_LENGTH_M,
    COURT_WIDTH_M,
    NET_Y_M,
    is_in_doubles_bounds,
)
from goodminton.calibration.geometry import (
    pixel_to_court_xy,
    pixel_to_height_at_xy,
    project_3d_to_pixel,
)
from goodminton.core.types import CalibrationData, FramePlayers, MatchType, PlayerDetection, TeamSide


@dataclass
class RawPersonDetection:
    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    keypoints_xyc: list[tuple[float, float, float]]


_SLOT_IDS: dict[str, int] = {
    "Near-1": 1,
    "Near-2": 2,
    "Far-1": 3,
    "Far-2": 4,
}


def _bbox_iou(
    a: tuple[float, float, float, float] | np.ndarray,
    b: tuple[float, float, float, float] | np.ndarray,
) -> float:
    ax1, ay1, ax2, ay2 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx1, by1, bx2, by2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return float(inter / (area_a + area_b - inter))


def _zone_hist(hsv_crop: np.ndarray) -> np.ndarray | None:
    """Compute a 30-D chromatic (12x2 HxV) + achromatic (6 V) histogram masking green court."""
    if hsv_crop.size == 0:
        return None
    h_ch = hsv_crop[:, :, 0]
    s_ch = hsv_crop[:, :, 1]
    v_ch = hsv_crop[:, :, 2]
    keep = ~((h_ch >= 35) & (h_ch <= 98) & (s_ch >= 35))
    if int(np.sum(keep)) >= 10:
        hk = h_ch[keep]
        sk = s_ch[keep]
        vk = v_ch[keep]
    else:
        hk = h_ch.reshape(-1)
        sk = s_ch.reshape(-1)
        vk = v_ch.reshape(-1)
    if hk.size == 0:
        return None

    hist = np.zeros(30, dtype=np.float32)
    chrom = (sk >= 50) & (vk >= 35)
    if np.any(chrom):
        hb = np.clip((hk[chrom].astype(np.int32) * 12) // 180, 0, 11)
        vb = (vk[chrom] >= 125).astype(np.int32)
        np.add.at(hist, hb * 2 + vb, 1.0)
    achrom = ~chrom
    if np.any(achrom):
        ab = np.clip((vk[achrom].astype(np.int32) * 6) // 256, 0, 5)
        np.add.at(hist, 24 + ab, 1.0)

    total = float(np.sum(hist))
    if total <= 0.0:
        return None
    return hist / total


def extract_appearance_descriptor(
    frame_bgr: np.ndarray | None,
    bbox_xyxy: tuple[float, float, float, float],
) -> np.ndarray | None:
    """Compute a 60-D upper+lower chromatic+achromatic HSV descriptor masking out green court."""
    if frame_bgr is None:
        return None
    fh, fw = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw = x2 - x1
    bh = y2 - y1
    if bw < 8.0 or bh < 16.0:
        return None

    def _crop_hist(y0f: float, y1f: float, x0f: float, x1f: float) -> np.ndarray | None:
        cx0 = max(0, int(round(x1 + x0f * bw)))
        cx1 = min(fw, int(round(x1 + x1f * bw)))
        cy0 = max(0, int(round(y1 + y0f * bh)))
        cy1 = min(fh, int(round(y1 + y1f * bh)))
        if cx1 <= cx0 or cy1 <= cy0:
            return None
        hsv = cv2.cvtColor(frame_bgr[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2HSV)
        return _zone_hist(hsv)

    # Wider upper band to capture sleeves/shoulders while skipping hair; middle-lower band for shorts
    uh = _crop_hist(0.14, 0.48, 0.08, 0.92)
    lh = _crop_hist(0.48, 0.78, 0.15, 0.85)
    if uh is None or lh is None:
        return None
    return np.concatenate([uh, lh]).astype(np.float32)


def _zone_distances(hist_a: np.ndarray, hist_b: np.ndarray) -> tuple[float, float]:
    half = hist_a.shape[0] // 2
    u_sim = float(np.sum(np.sqrt(np.maximum(0.0, hist_a[:half] * hist_b[:half]))))
    l_sim = float(np.sum(np.sqrt(np.maximum(0.0, hist_a[half:] * hist_b[half:]))))
    d_upper = max(0.0, 1.0 - min(1.0, u_sim))
    d_lower = max(0.0, 1.0 - min(1.0, l_sim))
    return d_upper, d_lower


def appearance_distance(
    hist_a: np.ndarray | None,
    hist_b: np.ndarray | None,
    team: TeamSide = "near",
    weights: tuple[float, float] | None = None,
) -> float:
    """Bhattacharyya distance in [0, 1] between two upper+lower descriptors."""
    if hist_a is None or hist_b is None:
        return 0.40
    if hist_a.shape != hist_b.shape:
        return 0.40
    d_upper, d_lower = _zone_distances(hist_a, hist_b)
    if weights is not None:
        w_u, w_l = weights
    elif team == "far":
        w_u, w_l = 0.50, 0.50
    else:
        w_u, w_l = 0.45, 0.55
    return w_u * d_upper + w_l * d_lower


def _court_outside_margin(xy: tuple[float, float] | np.ndarray) -> float:
    """Euclidean distance (meters) outside the BWF doubles court rectangle; 0.0 if inside."""
    dx = max(0.0, -float(xy[0]), float(xy[0]) - COURT_WIDTH_M)
    dy = max(0.0, -float(xy[1]), float(xy[1]) - COURT_LENGTH_M)
    return float(np.hypot(dx, dy))


def _expected_person_height_px(
    cal: CalibrationData, cx: float, cy: float, height_m: float = 1.70
) -> float | None:
    pts = project_3d_to_pixel(
        cal, np.array([[cx, cy, 0.0], [cx, cy, height_m]], dtype=np.float64)
    )
    h_px = float(pts[0, 1] - pts[1, 1])
    if not np.isfinite(h_px) or h_px < 12.0 or h_px > 2000.0:
        return None
    return h_px


@dataclass
class _SlotState:
    slot_label: str
    team: TeamSide
    track_id: int
    initialized: bool = False
    xy: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    bbox_xyxy: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float64))
    bbox_size_ema: tuple[float, float] = (80.0, 180.0)
    height_m_ema: float = 1.70
    speed_mps: float = 0.0
    last_seen_t: float = 0.0
    missed_frames: int = 0
    off_court_frames: int = 0
    clean_hits: int = 0
    anchor_sum: np.ndarray | None = None
    anchor_count: int = 0
    ema_hist: np.ndarray | None = None
    last_unoverlapped_xy: np.ndarray | None = None
    last_unoverlapped_y2: float | None = None
    last_unoverlapped_h: float | None = None

    def anchor_hist(self) -> np.ndarray | None:
        if self.anchor_sum is not None and self.anchor_count > 0:
            return (self.anchor_sum / self.anchor_count).astype(np.float32)
        return None

    def effective_hist(self) -> np.ndarray | None:
        anchor = self.anchor_hist()
        if anchor is not None and self.ema_hist is not None:
            combined = 0.65 * anchor + 0.35 * self.ema_hist
            return combined.astype(np.float32)
        return anchor if anchor is not None else self.ema_hist


class DoublesSlotTracker:
    """Tracks up to 4 persistent doubles player slots (Near-1, Near-2, Far-1, Far-2)."""

    def __init__(
        self,
        runoff_x_m: float = 0.95,
        runoff_y_m: float = 1.2,
        max_per_side: int = 2,
        max_occlusion_frames: int = 75,
    ) -> None:
        self.runoff_x_m = runoff_x_m
        self.runoff_y_m = runoff_y_m
        self.max_per_side = max_per_side
        self.max_occlusion_frames = max_occlusion_frames
        self._slots: dict[str, _SlotState] = {}
        self._frame_hists: list[dict[str, np.ndarray]] = []
        self._frame_depth_unreliable: list[set[str]] = []
        self.reset()

    def reset(self) -> None:
        self._slots = {}
        self._frame_hists = []
        self._frame_depth_unreliable = []
        for team, prefix in (("near", "Near"), ("far", "Far")):
            for i in range(self.max_per_side):
                label = f"{prefix}-{i + 1}"
                self._slots[label] = _SlotState(
                    slot_label=label,
                    team=team,  # type: ignore[arg-type]
                    track_id=_SLOT_IDS.get(label, 10 + i),
                )

    def get_frame_appearance_history(self) -> list[dict[str, np.ndarray]]:
        return list(self._frame_hists)

    def get_frame_depth_unreliable(self) -> list[set[str]]:
        return [set(s) for s in self._frame_depth_unreliable]

    def get_team_anchors(self) -> dict[str, np.ndarray]:
        anchors: dict[str, np.ndarray] = {}
        for label, s in self._slots.items():
            ah = s.anchor_hist()
            if ah is not None:
                anchors[label] = ah
        return anchors

    @staticmethod
    def _team_appearance_weights(slots: list[_SlotState]) -> tuple[float, float]:
        if len(slots) >= 2 and slots[0].anchor_count >= 5 and slots[1].anchor_count >= 5:
            a0 = slots[0].anchor_hist()
            a1 = slots[1].anchor_hist()
            if a0 is not None and a1 is not None and a0.shape == a1.shape:
                sep_u, sep_l = _zone_distances(a0, a1)
                w_u = float(np.clip((sep_u + 0.05) / (sep_u + sep_l + 0.10), 0.15, 0.85))
                return (w_u, 1.0 - w_u)
        return (0.50, 0.50)

    @staticmethod
    def _classify_bottom_occlusion(
        det: RawPersonDetection,
        all_dets: list[RawPersonDetection],
        cal: CalibrationData,
    ) -> tuple[bool, RawPersonDetection | None]:
        """Classify whether det's lower legs are occluded (by image edge, same-side fg, or cross-net fg)."""
        x1, y1, x2, y2 = det.bbox_xyxy
        x_mid = 0.5 * (x1 + x2)
        det_w = max(1.0, x2 - x1)
        det_h = max(1.0, y2 - y1)
        det_xy = pixel_to_court_xy(cal, x_mid, y2, z=0.0)
        h_exp = (
            _expected_person_height_px(cal, det_xy[0], det_xy[1])
            if det_xy is not None
            else None
        )

        # 1. Image-edge truncation (e.g. near player partially out of bottom/side frame edge)
        if (
            x1 <= 4.0 or x2 >= cal.image_width - 4.0 or y2 >= cal.image_height - 4.0
        ) and h_exp is not None and det_h < 0.72 * h_exp:
            return True, None

        # 2. Foreground player overlap
        same_side_fg: RawPersonDetection | None = None
        best_fg_h = 0.0
        has_cross_net_occluder = False

        for other in all_dets:
            if other is det:
                continue
            fx1, fy1, fx2, fy2 = other.bbox_xyxy
            fg_w = max(1.0, fx2 - fx1)
            fg_h = max(1.0, fy2 - fy1)
            inter_x = max(0.0, min(x2, fx2) - max(x1, fx1))
            if inter_x / det_w < 0.38:
                continue
            if not (fy1 - 6.0 <= y2 <= fy2 - 8.0 and fg_h > 1.15 * det_h):
                continue

            fg_xy = pixel_to_court_xy(cal, 0.5 * (fx1 + fx2), fy2, z=0.0)
            is_cross_net = (
                fg_xy is not None
                and fg_xy[1] < NET_Y_M
                and (det_xy is None or det_xy[1] >= NET_Y_M)
                and det_w < 0.55 * fg_w
            )
            if is_cross_net:
                truncated = h_exp is not None and det_h < 0.72 * h_exp
            else:
                truncated = (
                    (h_exp is not None and det_h < 0.74 * h_exp)
                    or (det_h < 0.56 * fg_h and y2 <= fy1 + 0.62 * fg_h)
                )
            if not truncated:
                continue

            if is_cross_net:
                has_cross_net_occluder = True
            elif fg_h > best_fg_h:
                best_fg_h = fg_h
                same_side_fg = other

        if same_side_fg is not None:
            return True, same_side_fg
        if has_cross_net_occluder:
            return True, None
        return False, None

    @staticmethod
    def _has_foreground_bottom_overlap(
        det: RawPersonDetection,
        all_dets: list[RawPersonDetection],
    ) -> bool:
        """True if another closer box overlaps across `det`'s bottom edge (even if bent over)."""
        x1, _, x2, y2 = det.bbox_xyxy
        det_w = max(1.0, x2 - x1)
        for other in all_dets:
            if other is det:
                continue
            fx1, fy1, fx2, fy2 = other.bbox_xyxy
            inter_x = max(0.0, min(x2, fx2) - max(x1, fx1))
            if inter_x / det_w >= 0.38 and fy1 - 6.0 <= y2 <= fy2 - 8.0:
                return True
        return False

    @classmethod
    def _is_slot_bottom_occluded(
        cls,
        det: RawPersonDetection,
        slot: _SlotState,
        xy_pred: np.ndarray,
        all_dets: list[RawPersonDetection],
        cal: CalibrationData,
    ) -> bool:
        """True if det's lower legs are genuinely truncated upward relative to slot's floor plane."""
        x1, y1, x2, y2 = det.bbox_xyxy
        bh = max(1.0, y2 - y1)
        h_exp_slot = _expected_person_height_px(
            cal, float(xy_pred[0]), float(xy_pred[1]), height_m=slot.height_m_ema
        )
        y2_pred = float(
            project_3d_to_pixel(
                cal, np.array([[float(xy_pred[0]), float(xy_pred[1]), 0.0]], dtype=np.float64)
            )[0, 1]
        )

        # 1. Image-edge truncation
        if (
            (x1 <= 4.0 or x2 >= cal.image_width - 4.0 or y2 >= cal.image_height - 4.0)
            and h_exp_slot is not None
            and bh < 0.76 * h_exp_slot
        ):
            return True

        # 2. Foreground bottom overlap evaluated against clean pre-overlap anchor (prevents gradual drift)
        ref_y2 = (
            max(y2_pred, slot.last_unoverlapped_y2)
            if slot.last_unoverlapped_y2 is not None
            else y2_pred
        )
        ref_xy = slot.last_unoverlapped_xy if slot.last_unoverlapped_xy is not None else xy_pred
        h_exp_ref = _expected_person_height_px(
            cal, float(ref_xy[0]), float(ref_xy[1]), height_m=slot.height_m_ema
        )
        ref_h = max(h_exp_ref or 0.0, slot.last_unoverlapped_h or 0.0)

        if cls._has_foreground_bottom_overlap(det, all_dets):
            if y2 < ref_y2 - 5.0 and ref_h > 0.0 and bh < 0.94 * ref_h:
                return True
            if h_exp_ref is not None and bh < 0.72 * h_exp_ref:
                return True
            raw_xy = pixel_to_court_xy(cal, 0.5 * (x1 + x2), y2, z=0.0)
            if (
                raw_xy is not None
                and raw_xy[1] > COURT_LENGTH_M + 0.35
                and (
                    slot.last_unoverlapped_xy is None
                    or float(slot.last_unoverlapped_xy[1]) < COURT_LENGTH_M
                )
            ):
                return True

        # 3. Clear same-side waist/torso truncation behind foreground partner
        occ, same_side_fg = cls._classify_bottom_occlusion(det, all_dets, cal)
        if occ and same_side_fg is not None and y2 < ref_y2 - 5.0:
            return True

        return False

    @classmethod
    def _project_detection_court_xy(
        cls,
        det: RawPersonDetection,
        all_dets: list[RawPersonDetection],
        cal: CalibrationData,
        slot_hints: list[_SlotState] | None = None,
    ) -> tuple[tuple[float, float] | None, bool]:
        """Project shoe-sole bbox bottom (or occlusion-compensated foot) to court XY."""
        x1, y1, x2, y2 = det.bbox_xyxy
        x_mid = 0.5 * (x1 + x2)
        kps = det.keypoints_xyc

        bottom_occluded, same_side_fg = cls._classify_bottom_occlusion(det, all_dets, cal)
        if same_side_fg is not None:
            if len(kps) >= 13:
                lh, rh = kps[11], kps[12]
                valid_hips = [p for p in (lh, rh) if p[2] > 0.25]
                if valid_hips:
                    u = float(np.mean([p[0] for p in valid_hips]))
                    v = float(np.mean([p[1] for p in valid_hips]))
                    xy = pixel_to_court_xy(cal, u, v, z=0.95)
                    if xy is not None:
                        return xy, True
            fg_h = max(1.0, same_side_fg.bbox_xyxy[3] - same_side_fg.bbox_xyxy[1])
            y2_est = max(y2, min(same_side_fg.bbox_xyxy[3] - 4.0, y1 + 0.86 * fg_h))
            xy_est = pixel_to_court_xy(cal, x_mid, y2_est, z=0.0)
            if xy_est is not None:
                return xy_est, True

        if bottom_occluded:
            det_xy_raw = pixel_to_court_xy(cal, x_mid, y2, z=0.0)
            h_est: float | None = None
            if slot_hints:
                best_dx = 100.0
                for s in slot_hints:
                    if not s.initialized:
                        continue
                    # Only borrow height hint from slots on the matching half / vertical band
                    if det_xy_raw is not None:
                        det_team = "near" if det_xy_raw[1] < NET_Y_M else "far"
                        if s.team != det_team:
                            continue
                    s_mid = 0.5 * (s.bbox_xyxy[0] + s.bbox_xyxy[2])
                    dx = abs(x_mid - s_mid)
                    if dx < best_dx:
                        best_dx = dx
                        h_est = s.bbox_size_ema[1]
            if h_est is None and det_xy_raw is not None:
                h_est = _expected_person_height_px(cal, det_xy_raw[0], det_xy_raw[1])
            if h_est is not None:
                y2_est = max(y2, y1 + h_est)
                xy_est = pixel_to_court_xy(cal, x_mid, y2_est, z=0.0)
                if xy_est is not None:
                    return xy_est, True

        return pixel_to_court_xy(cal, x_mid, y2, z=0.0), bottom_occluded

    @staticmethod
    def _estimate_wrist_height(
        det: RawPersonDetection, cal: CalibrationData, court_xy: tuple[float, float]
    ) -> float | None:
        kps = det.keypoints_xyc
        if len(kps) < 11:
            return None
        heights: list[float] = []
        for idx in (9, 10):
            u, v, c = kps[idx]
            if c > 0.25:
                z = pixel_to_height_at_xy(cal, u, v, court_xy[0], court_xy[1])
                if z is not None and 0.0 <= z <= 3.5:
                    heights.append(z)
        return round(max(heights), 3) if heights else None

    def _clamp_xy(self, xy: np.ndarray) -> np.ndarray:
        return np.array(
            [
                np.clip(xy[0], -self.runoff_x_m, COURT_WIDTH_M + self.runoff_x_m),
                np.clip(xy[1], -self.runoff_y_m, COURT_LENGTH_M + self.runoff_y_m),
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _is_clean_crop(
        det: RawPersonDetection,
        all_dets: list[RawPersonDetection],
        cal: CalibrationData,
        bottom_occluded: bool,
    ) -> bool:
        if bottom_occluded or det.confidence < 0.45:
            return False
        x1, y1, x2, y2 = det.bbox_xyxy
        if x1 <= 6.0 or x2 >= cal.image_width - 6.0 or y1 <= 6.0 or y2 >= cal.image_height - 6.0:
            return False
        max_other_iou = max(
            (_bbox_iou(det.bbox_xyxy, o.bbox_xyxy) for o in all_dets if o is not det),
            default=0.0,
        )
        return max_other_iou < 0.08

    def _update_slot_appearance(
        self,
        slot: _SlotState,
        det: RawPersonDetection,
        hist: np.ndarray | None,
        all_dets: list[RawPersonDetection],
        cal: CalibrationData,
        bottom_occluded: bool = False,
        teammate: _SlotState | None = None,
        weights: tuple[float, float] | None = None,
    ) -> bool:
        if hist is None or not self._is_clean_crop(det, all_dets, cal, bottom_occluded):
            return False

        # Anti-poisoning guard: once both teammates have distinct anchors, reject samples closer to teammate
        if (
            slot.anchor_count >= 12
            and teammate is not None
            and teammate.anchor_count >= 12
        ):
            s_anchor = slot.anchor_hist()
            t_anchor = teammate.anchor_hist()
            if (
                s_anchor is not None
                and t_anchor is not None
                and appearance_distance(s_anchor, t_anchor, team=slot.team, weights=weights) >= 0.10
            ):
                d_self = appearance_distance(hist, s_anchor, team=slot.team, weights=weights)
                d_mate = appearance_distance(hist, t_anchor, team=slot.team, weights=weights)
                if d_self > d_mate + 0.03:
                    return False

        slot.clean_hits += 1
        if slot.anchor_count < 30:
            slot.anchor_sum = hist.copy() if slot.anchor_sum is None else (slot.anchor_sum + hist)
            slot.anchor_count += 1
        if slot.ema_hist is None:
            slot.ema_hist = hist.copy()
        else:
            slot.ema_hist = (0.92 * slot.ema_hist + 0.08 * hist).astype(np.float32)
        return True

    def update(
        self,
        raw_detections: list[RawPersonDetection],
        frame_bgr: np.ndarray | None,
        calibration: CalibrationData,
        timestamp_s: float,
    ) -> list[PlayerDetection]:
        init_hints = [s for s in self._slots.values() if s.initialized]

        # 1. Project detections (shoe sole or occlusion-compensated foot) and filter to court + runoff
        side_cands: dict[TeamSide, list[dict]] = {"near": [], "far": []}
        for det in raw_detections:
            xy, bottom_occluded = self._project_detection_court_xy(
                det, raw_detections, calibration, slot_hints=init_hints
            )
            if xy is None:
                continue
            cx, cy = xy
            if not (
                -self.runoff_x_m <= cx <= COURT_WIDTH_M + self.runoff_x_m
                and -self.runoff_y_m <= cy <= COURT_LENGTH_M + self.runoff_y_m
            ):
                continue
            team: TeamSide = "near" if cy < NET_Y_M else "far"
            hist = extract_appearance_descriptor(frame_bgr, det.bbox_xyxy)
            fg_bottom_overlap = self._has_foreground_bottom_overlap(det, raw_detections)
            raw_xy_pt = pixel_to_court_xy(
                calibration,
                0.5 * (det.bbox_xyxy[0] + det.bbox_xyxy[2]),
                det.bbox_xyxy[3],
                z=0.0,
            )
            side_cands[team].append(
                {
                    "det": det,
                    "xy": np.array([cx, cy], dtype=np.float64),
                    "raw_xy": np.array(raw_xy_pt, dtype=np.float64) if raw_xy_pt is not None else None,
                    "hist": hist,
                    "bottom_occluded": bottom_occluded,
                    "fg_bottom_overlap": fg_bottom_overlap,
                }
            )

        out: list[PlayerDetection] = []
        frame_hist_rec: dict[str, np.ndarray] = {}
        frame_depth_unreliable_rec: set[str] = set()

        for team, prefix in (("near", "Near"), ("far", "Far")):
            slots = [self._slots[f"{prefix}-{i + 1}"] for i in range(self.max_per_side)]
            cands = side_cands[team]  # type: ignore[index]
            app_weights = self._team_appearance_weights(slots)

            # Predict initialized slots forward (standing still if previously unseen)
            preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for s in slots:
                if s.initialized:
                    if s.missed_frames > 0:
                        preds[s.slot_label] = (s.xy.copy(), s.bbox_xyxy.copy())
                    else:
                        dt = max(0.0, min(0.25, timestamp_s - s.last_seen_t))
                        xy_pred = self._clamp_xy(s.xy + s.vel * dt)
                        p_cur = project_3d_to_pixel(
                            calibration, np.array([[s.xy[0], s.xy[1], 0.0]])
                        )[0]
                        p_prd = project_3d_to_pixel(
                            calibration, np.array([[xy_pred[0], xy_pred[1], 0.0]])
                        )[0]
                        shift_x = float(p_prd[0] - p_cur[0])
                        shift_y = float(p_prd[1] - p_cur[1])
                        bbox_pred = s.bbox_xyxy + np.array([shift_x, shift_y, shift_x, shift_y])
                        preds[s.slot_label] = (xy_pred, bbox_pred)

            init_slots = [s for s in slots if s.initialized]
            slot_by_label = {s.slot_label: s for s in init_slots}
            slot_match: dict[str, int] = {}
            matched_slots: set[str] = set()
            matched_cands: set[int] = set()

            if init_slots and cands:
                close_crossing = (
                    len(init_slots) == 2
                    and float(
                        np.linalg.norm(
                            preds[init_slots[0].slot_label][0] - preds[init_slots[1].slot_label][0]
                        )
                    )
                    < 2.1
                )
                active_gate_base = 1.45 if team == "near" else 1.65
                cost = np.full((len(init_slots), len(cands)), 1e4, dtype=np.float64)
                for si, s in enumerate(init_slots):
                    xy_pred, bbox_pred = preds[s.slot_label]
                    pos_gate = (
                        min(3.2, 1.5 + 0.08 * s.missed_frames)
                        if s.missed_frames > 0
                        else active_gate_base
                    )
                    if s.missed_frames > 0 or close_crossing:
                        w_pos, w_app, w_iou = 0.45, 2.00, 0.30
                    else:
                        w_pos, w_app, w_iou = 0.65, 1.40, 0.45

                    s_hist = s.effective_hist()
                    slot_out = _court_outside_margin(s.xy)
                    for ci, c in enumerate(cands):
                        det_c: RawPersonDetection = c["det"]
                        bx1, by1, bx2, by2 = det_c.bbox_xyxy
                        slot_bottom_occ = self._is_slot_bottom_occluded(
                            det_c, s, xy_pred, raw_detections, calibration
                        )
                        if slot_bottom_occ and s.missed_frames > 0 and det_c.confidence < 0.30:
                            continue

                        if slot_bottom_occ:
                            y2_pred = float(
                                project_3d_to_pixel(
                                    calibration,
                                    np.array([[float(xy_pred[0]), float(xy_pred[1]), 0.0]], dtype=np.float64),
                                )[0, 1]
                            )
                            xy_s = pixel_to_court_xy(calibration, 0.5 * (bx1 + bx2), y2_pred, z=0.0)
                            x_est = float(xy_s[0]) if xy_s is not None else float(c["xy"][0])
                            xy_cand = self._clamp_xy(np.array([x_est, float(s.xy[1])], dtype=np.float64))
                        else:
                            raw_xy = c.get("raw_xy")
                            if raw_xy is not None and (
                                (team == "near" and raw_xy[1] < NET_Y_M + 0.3)
                                or (team == "far" and raw_xy[1] >= NET_Y_M - 0.3)
                            ):
                                xy_cand = self._clamp_xy(raw_xy)
                            else:
                                xy_cand = c["xy"]

                        dist = float(np.linalg.norm(xy_cand - xy_pred))
                        d_app = appearance_distance(
                            s_hist, c["hist"], team=team, weights=app_weights  # type: ignore[arg-type]
                        )
                        cand_out = _court_outside_margin(xy_cand)
                        if (
                            d_app < 0.22
                            and len(cands) <= 2
                            and s.missed_frames >= 5
                            and cand_out <= 0.35
                        ):
                            eff_gate = 4.5
                        elif cand_out > 0.40:
                            if s.missed_frames > 0 and slot_out <= 0.35:
                                eff_gate = min(pos_gate, 0.95)
                            else:
                                eff_gate = min(pos_gate, 1.15)
                        else:
                            eff_gate = pos_gate
                        if dist > eff_gate:
                            continue

                        iou = _bbox_iou(bbox_pred, det_c.bbox_xyxy) if s.missed_frames == 0 else 0.0
                        swap_penalty = 0.0
                        if (
                            len(init_slots) == 2
                            and init_slots[0].missed_frames == 0
                            and init_slots[1].missed_frames == 0
                        ):
                            other = init_slots[1 - si]
                            dx_slots = float(s.xy[0] - other.xy[0])
                            dx_cand_to_other = float(xy_cand[0] - other.xy[0])
                            if abs(dx_slots) > 0.8 and (dx_slots * dx_cand_to_other) < 0:
                                swap_penalty = 0.25

                        off_court_pen = 0.85 * max(0.0, cand_out - 0.25)
                        cost[si, ci] = (
                            w_pos * (dist / pos_gate)
                            + w_app * d_app
                            - w_iou * iou
                            + swap_penalty
                            + off_court_pen
                            - 0.10 * det_c.confidence
                        )

                row_ind, col_ind = linear_sum_assignment(cost)
                for r_i, c_i in zip(row_ind, col_ind):
                    if cost[r_i, c_i] >= 900.0:
                        continue
                    slot = init_slots[r_i]
                    slot_match[slot.slot_label] = c_i
                    matched_slots.add(slot.slot_label)
                    matched_cands.add(c_i)

                # Recover slots stuck/held off-court when an unmatched player is cleanly inside the court
                unmatched_in_court = [
                    ci
                    for ci, c in enumerate(cands)
                    if ci not in matched_cands
                    and _court_outside_margin(c["xy"]) <= 0.25
                    and c["det"].confidence >= 0.45
                    and not c["bottom_occluded"]
                ]
                if unmatched_in_court:
                    recoverable: list[tuple[int, _SlotState]] = []
                    for s in init_slots:
                        if s.slot_label not in matched_slots:
                            if (
                                _court_outside_margin(s.xy) > 0.45 and s.missed_frames >= 5
                            ) or s.missed_frames >= 25:
                                recoverable.append((0, s))
                        else:
                            cur_ci = slot_match[s.slot_label]
                            if (
                                _court_outside_margin(cands[cur_ci]["xy"]) > 0.50
                                and s.off_court_frames >= 8
                            ):
                                recoverable.append((1, s))
                    recoverable.sort(key=lambda item: (item[0], -item[1].off_court_frames, -item[1].missed_frames))
                    remaining_in_court = list(unmatched_in_court)
                    for kind, s in recoverable:
                        if not remaining_in_court:
                            break
                        anchor_h = s.anchor_hist()
                        ref_hist = anchor_h if anchor_h is not None else s.effective_hist()
                        best_ci = min(
                            remaining_in_court,
                            key=lambda ci: (
                                appearance_distance(
                                    ref_hist,
                                    cands[ci]["hist"],
                                    team=team,  # type: ignore[arg-type]
                                    weights=app_weights,
                                ),
                                float(np.linalg.norm(cands[ci]["xy"] - s.xy)),
                            ),
                        )
                        if kind == 1 and s.anchor_count >= 12 and ref_hist is not None:
                            cur_ci = slot_match[s.slot_label]
                            d_in = appearance_distance(
                                ref_hist, cands[best_ci]["hist"], team=team, weights=app_weights  # type: ignore[arg-type]
                            )
                            d_cur = appearance_distance(
                                ref_hist, cands[cur_ci]["hist"], team=team, weights=app_weights  # type: ignore[arg-type]
                            )
                            if d_in > d_cur + 0.15:
                                continue
                        if s.slot_label in slot_match:
                            old_ci = slot_match[s.slot_label]
                            matched_cands.discard(old_ci)
                        slot_match[s.slot_label] = best_ci
                        matched_slots.add(s.slot_label)
                        matched_cands.add(best_ci)
                        remaining_in_court.remove(best_ci)
                        s.vel = np.zeros(2, dtype=np.float64)

                for slot_label, c_i in slot_match.items():
                    slot = slot_by_label[slot_label]
                    cand = cands[c_i]
                    det = cand["det"]
                    bx1, by1, bx2, by2 = det.bbox_xyxy
                    xy_pred = preds[slot.slot_label][0]
                    slot_bottom_occ = self._is_slot_bottom_occluded(
                        det, slot, xy_pred, raw_detections, calibration
                    )
                    if slot_bottom_occ:
                        y2_pred = float(
                            project_3d_to_pixel(
                                calibration,
                                np.array([[float(xy_pred[0]), float(xy_pred[1]), 0.0]], dtype=np.float64),
                            )[0, 1]
                        )
                        xy_s = pixel_to_court_xy(calibration, 0.5 * (bx1 + bx2), y2_pred, z=0.0)
                        x_est = float(xy_s[0]) if xy_s is not None else float(cand["xy"][0])
                        xy_new = self._clamp_xy(np.array([x_est, float(slot.xy[1])], dtype=np.float64))
                        frame_depth_unreliable_rec.add(slot.slot_label)
                    else:
                        raw_xy = cand.get("raw_xy")
                        if raw_xy is not None and (
                            (team == "near" and raw_xy[1] < NET_Y_M + 0.3)
                            or (team == "far" and raw_xy[1] >= NET_Y_M - 0.3)
                        ):
                            xy_new = self._clamp_xy(raw_xy)
                        else:
                            xy_new = cand["xy"]

                    dt = timestamp_s - slot.last_seen_t
                    if 0.005 <= dt <= 1.0:
                        raw_vel = (xy_new - slot.xy) / dt
                        speed_raw = float(np.linalg.norm(raw_vel))
                        if speed_raw > 11.0:
                            raw_vel = raw_vel * (11.0 / speed_raw)
                        slot.vel = 0.45 * raw_vel + 0.55 * slot.vel
                        inst_spd = min(11.0, speed_raw)
                        slot.speed_mps = 0.35 * inst_spd + 0.65 * slot.speed_mps

                    slot.xy = xy_new
                    slot.bbox_xyxy = np.array(det.bbox_xyxy, dtype=np.float64)
                    if not slot_bottom_occ:
                        bw = float(det.bbox_xyxy[2] - det.bbox_xyxy[0])
                        bh = float(det.bbox_xyxy[3] - det.bbox_xyxy[1])
                        slot.bbox_size_ema = (
                            0.8 * slot.bbox_size_ema[0] + 0.2 * bw,
                            0.8 * slot.bbox_size_ema[1] + 0.2 * bh,
                        )
                        if det.confidence >= 0.55 and not cand["fg_bottom_overlap"]:
                            h_m = pixel_to_height_at_xy(
                                calibration,
                                0.5 * (det.bbox_xyxy[0] + det.bbox_xyxy[2]),
                                det.bbox_xyxy[1],
                                float(xy_new[0]),
                                float(xy_new[1]),
                            )
                            if h_m is not None and 1.25 <= h_m <= 2.15:
                                slot.height_m_ema = float(
                                    np.clip(0.90 * slot.height_m_ema + 0.10 * h_m, 1.40, 1.95)
                                )
                        if not cand["fg_bottom_overlap"]:
                            slot.last_unoverlapped_xy = xy_new.copy()
                            slot.last_unoverlapped_y2 = float(by2)
                            slot.last_unoverlapped_h = float(by2 - by1)
                        teammate = next((o for o in slots if o is not slot), None)
                        updated = self._update_slot_appearance(
                            slot,
                            det,
                            cand["hist"],
                            raw_detections,
                            calibration,
                            bottom_occluded=False,
                            teammate=teammate,
                            weights=app_weights,
                        )
                        if (
                            updated
                            and cand["hist"] is not None
                            and self._is_clean_crop(det, raw_detections, calibration, False)
                        ):
                            frame_hist_rec[slot.slot_label] = cand["hist"]

                    slot.last_seen_t = timestamp_s
                    slot.missed_frames = 0
                    slot.off_court_frames = (
                        slot.off_court_frames + 1 if _court_outside_margin(slot.xy) > 0.45 else 0
                    )
                    out.append(
                        PlayerDetection(
                            track_id=slot.track_id,
                            team=team,  # type: ignore[arg-type]
                            slot_label=slot.slot_label,
                            bbox_xyxy=tuple(round(float(v), 2) for v in det.bbox_xyxy),  # type: ignore[arg-type]
                            confidence=round(float(det.confidence), 4),
                            keypoints_xyc=[
                                (round(float(kx), 2), round(float(ky), 2), round(float(kc), 3))
                                for kx, ky, kc in det.keypoints_xyc
                            ],
                            court_xy=(round(float(xy_new[0]), 3), round(float(xy_new[1]), 3)),
                            speed_mps=round(float(slot.speed_mps), 3),
                            wrist_height_m=self._estimate_wrist_height(
                                det, calibration, (float(xy_new[0]), float(xy_new[1]))
                            ),
                            is_occluded=False,
                        )
                    )

            # Initialize any free uninitialized slots from remaining strong detections (on-court first, then left-to-right)
            uninit_slots = [s for s in slots if not s.initialized]
            if uninit_slots:
                rem = []
                for ci, c in enumerate(cands):
                    if ci in matched_cands:
                        continue
                    cand_out = _court_outside_margin(c["xy"])
                    conf = c["det"].confidence
                    if (
                        cand_out <= 0.45
                        and (conf >= 0.25 or (cand_out <= 0.35 and conf >= 0.16))
                    ) or (0.45 < cand_out <= 0.85 and conf >= 0.45):
                        rem.append(c)
                rem.sort(
                    key=lambda c: (
                        0 if _court_outside_margin(c["xy"]) <= 0.45 else 1,
                        _court_outside_margin(c["xy"]),
                        -c["det"].confidence,
                    )
                )
                chosen = sorted(rem[: len(uninit_slots)], key=lambda c: float(c["xy"][0]))
                for slot, cand in zip(uninit_slots, chosen):
                    det = cand["det"]
                    xy_new = cand["xy"]
                    slot.initialized = True
                    slot.xy = xy_new
                    slot.vel = np.zeros(2, dtype=np.float64)
                    slot.bbox_xyxy = np.array(det.bbox_xyxy, dtype=np.float64)
                    slot.bbox_size_ema = (
                        float(det.bbox_xyxy[2] - det.bbox_xyxy[0]),
                        float(det.bbox_xyxy[3] - det.bbox_xyxy[1]),
                    )
                    h_init = pixel_to_height_at_xy(
                        calibration,
                        0.5 * (det.bbox_xyxy[0] + det.bbox_xyxy[2]),
                        det.bbox_xyxy[1],
                        float(xy_new[0]),
                        float(xy_new[1]),
                    )
                    slot.height_m_ema = (
                        float(h_init)
                        if (h_init is not None and 1.40 <= h_init <= 1.95)
                        else 1.70
                    )
                    if cand["bottom_occluded"]:
                        frame_depth_unreliable_rec.add(slot.slot_label)
                    elif not cand["fg_bottom_overlap"]:
                        slot.last_unoverlapped_xy = xy_new.copy()
                        slot.last_unoverlapped_y2 = float(det.bbox_xyxy[3])
                        slot.last_unoverlapped_h = float(det.bbox_xyxy[3] - det.bbox_xyxy[1])
                    slot.last_seen_t = timestamp_s
                    slot.missed_frames = 0
                    slot.off_court_frames = (
                        1 if _court_outside_margin(xy_new) > 0.45 else 0
                    )
                    slot.speed_mps = 0.0
                    teammate = next((o for o in slots if o is not slot), None)
                    updated = self._update_slot_appearance(
                        slot,
                        det,
                        cand["hist"],
                        raw_detections,
                        calibration,
                        bottom_occluded=cand["bottom_occluded"],
                        teammate=teammate,
                        weights=app_weights,
                    )
                    if (
                        updated
                        and cand["hist"] is not None
                        and self._is_clean_crop(
                            det, raw_detections, calibration, cand["bottom_occluded"]
                        )
                    ):
                        frame_hist_rec[slot.slot_label] = cand["hist"]
                    matched_slots.add(slot.slot_label)
                    out.append(
                        PlayerDetection(
                            track_id=slot.track_id,
                            team=team,  # type: ignore[arg-type]
                            slot_label=slot.slot_label,
                            bbox_xyxy=tuple(round(float(v), 2) for v in det.bbox_xyxy),  # type: ignore[arg-type]
                            confidence=round(float(det.confidence), 4),
                            keypoints_xyc=[
                                (round(float(kx), 2), round(float(ky), 2), round(float(kc), 3))
                                for kx, ky, kc in det.keypoints_xyc
                            ],
                            court_xy=(round(float(xy_new[0]), 3), round(float(xy_new[1]), 3)),
                            speed_mps=0.0,
                            wrist_height_m=self._estimate_wrist_height(
                                det, calibration, (float(xy_new[0]), float(xy_new[1]))
                            ),
                            is_occluded=False,
                        )
                    )

            # Hold unmatched initialized slots standing still at their last known position (no drift, no expiry)
            for slot in slots:
                if not slot.initialized or slot.slot_label in matched_slots:
                    continue
                slot.missed_frames += 1
                if _court_outside_margin(slot.xy) > 0.45:
                    slot.off_court_frames += 1
                slot.vel = np.zeros(2, dtype=np.float64)
                slot.speed_mps = 0.0
                conf_decay = max(0.05, 0.35 * (0.98 ** min(slot.missed_frames, 120)))
                out.append(
                    PlayerDetection(
                        track_id=slot.track_id,
                        team=team,  # type: ignore[arg-type]
                        slot_label=slot.slot_label,
                        bbox_xyxy=tuple(round(float(v), 2) for v in slot.bbox_xyxy),  # type: ignore[arg-type]
                        confidence=round(float(conf_decay), 4),
                        keypoints_xyc=[],
                        court_xy=(round(float(slot.xy[0]), 3), round(float(slot.xy[1]), 3)),
                        speed_mps=0.0,
                        wrist_height_m=None,
                        is_occluded=True,
                    )
                )

        self._frame_hists.append(frame_hist_rec)
        self._frame_depth_unreliable.append(frame_depth_unreliable_rec)
        return out


def detect_match_type(
    raw_batches: list[list[RawPersonDetection]],
    calibration: CalibrationData,
    min_conf: float = 0.30,
    margin_x_m: float = 0.25,
    margin_y_m: float = 0.35,
) -> tuple[MatchType, dict[str, float]]:
    """Infer whether a match is `singles` (1v1) or `doubles` (2v2) from sampled frames."""
    totals: list[int] = []
    nears: list[int] = []
    fars: list[int] = []

    for raw_dets in raw_batches:
        n_near = 0
        n_far = 0
        for det in raw_dets:
            if det.confidence < min_conf:
                continue
            xy, _ = DoublesSlotTracker._project_detection_court_xy(det, raw_dets, calibration)
            if xy is None:
                continue
            cx, cy = xy
            if not (
                -margin_x_m <= cx <= COURT_WIDTH_M + margin_x_m
                and -margin_y_m <= cy <= COURT_LENGTH_M + margin_y_m
            ):
                continue
            if cy < NET_Y_M:
                n_near += 1
            else:
                n_far += 1
        total = n_near + n_far
        if total > 0:
            totals.append(total)
            nears.append(n_near)
            fars.append(n_far)

    if not totals:
        return "doubles", {
            "active_frames": 0.0,
            "median_total": 0.0,
            "frac_ge3": 0.0,
            "frac_near_ge2": 0.0,
            "frac_far_ge2": 0.0,
        }

    tot_arr = np.asarray(totals, dtype=np.float64)
    near_arr = np.asarray(nears, dtype=np.float64)
    far_arr = np.asarray(fars, dtype=np.float64)
    med_total = float(np.median(tot_arr))
    frac_ge3 = float(np.mean(tot_arr >= 3.0))
    frac_near_ge2 = float(np.mean(near_arr >= 2.0))
    frac_far_ge2 = float(np.mean(far_arr >= 2.0))
    is_doubles = med_total >= 3.0 or frac_ge3 >= 0.35 or (frac_near_ge2 >= 0.40 and frac_far_ge2 >= 0.40)
    match_type: MatchType = "doubles" if is_doubles else "singles"
    return match_type, {
        "active_frames": float(len(totals)),
        "median_total": round(med_total, 2),
        "frac_ge3": round(frac_ge3, 3),
        "frac_near_ge2": round(frac_near_ge2, 3),
        "frac_far_ge2": round(frac_far_ge2, 3),
    }


def _verify_and_fix_team_swaps_impl(
    frame_players: list[FramePlayers],
    frame_hists: list[dict[str, np.ndarray]] | None = None,
    team_anchors: dict[str, np.ndarray] | None = None,
    max_gap_frames: int = 90,
    frame_depth_unreliable: list[set[str]] | None = None,
) -> tuple[list[FramePlayers], list[set[str]] | None]:
    """Internal Viterbi swap repair that also updates a copied depth-unreliable schedule."""
    depth_unrel = (
        [set(s) for s in frame_depth_unreliable]
        if frame_depth_unreliable is not None
        else None
    )
    if not frame_players or not frame_hists or len(frame_hists) != len(frame_players):
        return [fp.model_copy(deep=True) for fp in frame_players], depth_unrel

    out = [fp.model_copy(deep=True) for fp in frame_players]
    n_frames = len(out)

    for team, slot_a, slot_b in (("near", "Near-1", "Near-2"), ("far", "Far-1", "Far-2")):
        # 1. Build clean global prototypes
        h_a_list = [h[slot_a] for h in frame_hists if slot_a in h][:30]
        h_b_list = [h[slot_b] for h in frame_hists if slot_b in h][:30]
        proto_a = (
            team_anchors[slot_a]
            if team_anchors and slot_a in team_anchors
            else (np.mean(h_a_list, axis=0).astype(np.float32) if h_a_list else None)
        )
        proto_b = (
            team_anchors[slot_b]
            if team_anchors and slot_b in team_anchors
            else (np.mean(h_b_list, axis=0).astype(np.float32) if h_b_list else None)
        )
        if proto_a is None or proto_b is None or proto_a.shape != proto_b.shape:
            continue

        sep_u, sep_l = _zone_distances(proto_a, proto_b)
        w_u = float(np.clip((sep_u + 0.05) / (sep_u + sep_l + 0.10), 0.15, 0.85))
        weights = (w_u, 1.0 - w_u)
        if appearance_distance(proto_a, proto_b, team=team, weights=weights) < 0.10:  # type: ignore[arg-type]
            continue

        # 2. Identify ambiguity frames
        slot_pairs: list[tuple[PlayerDetection | None, PlayerDetection | None]] = []
        ambig = [False] * n_frames
        for t in range(n_frames):
            pa = next((p for p in out[t].players if p.slot_label == slot_a), None)
            pb = next((p for p in out[t].players if p.slot_label == slot_b), None)
            slot_pairs.append((pa, pb))
            if pa is None or pb is None or pa.is_occluded or pb.is_occluded:
                ambig[t] = True
                continue
            if _bbox_iou(pa.bbox_xyxy, pb.bbox_xyxy) >= 0.05:
                ambig[t] = True
                continue
            if (
                float(np.hypot(pa.court_xy[0] - pb.court_xy[0], pa.court_xy[1] - pb.court_xy[1])) < 0.9
                and abs(pa.bbox_xyxy[3] - pb.bbox_xyxy[3]) < 22.0
            ):
                ambig[t] = True
                continue
            if t > 0:
                pa_p, pb_p = slot_pairs[t - 1]
                if pa_p is not None and pb_p is not None and not pa_p.is_occluded and not pb_p.is_occluded:
                    da = float(np.hypot(pa.court_xy[0] - pa_p.court_xy[0], pa.court_xy[1] - pa_p.court_xy[1]))
                    db = float(np.hypot(pb.court_xy[0] - pb_p.court_xy[0], pb.court_xy[1] - pb_p.court_xy[1]))
                    if da > 0.75 or db > 0.75:
                        ambig[t] = True

        # 3. Extract contiguous clean segments of length >= 2
        segments: list[tuple[int, int]] = []
        i = 0
        while i < n_frames:
            if not ambig[i]:
                j = i
                while j + 1 < n_frames and not ambig[j + 1]:
                    j += 1
                if j - i + 1 >= 2:
                    segments.append((i, j))
                i = j + 1
            else:
                i += 1
        if not segments:
            continue

        # 4. 2-state Viterbi DP (state 0 = normal, state 1 = swapped)
        n_seg = len(segments)
        dp = np.zeros((n_seg, 2), dtype=np.float64)
        back = np.zeros((n_seg, 2), dtype=np.int32)

        for k, (s0, s1) in enumerate(segments):
            c0_vals: list[float] = []
            c1_vals: list[float] = []
            for t in range(s0, s1 + 1):
                ha = frame_hists[t].get(slot_a)
                hb = frame_hists[t].get(slot_b)
                if ha is not None and hb is not None:
                    c0_vals.append(
                        0.5
                        * (
                            appearance_distance(proto_a, ha, team=team, weights=weights)  # type: ignore[arg-type]
                            + appearance_distance(proto_b, hb, team=team, weights=weights)  # type: ignore[arg-type]
                        )
                    )
                    c1_vals.append(
                        0.5
                        * (
                            appearance_distance(proto_a, hb, team=team, weights=weights)  # type: ignore[arg-type]
                            + appearance_distance(proto_b, ha, team=team, weights=weights)  # type: ignore[arg-type]
                        )
                    )
            if c0_vals:
                ev = min(15.0, float(len(c0_vals)))
                u0 = ev * float(np.mean(c0_vals))
                u1 = ev * float(np.mean(c1_vals))
            else:
                u0, u1 = 0.0, 0.0
            if k == 0:
                if u0 <= u1:
                    u0 -= 0.3
                dp[0, 0] = u0
                dp[0, 1] = u1
                continue

            prev_end = segments[k - 1][1]
            pa_e, pb_e = slot_pairs[prev_end]
            pa_s, pb_s = slot_pairs[s0]
            unary = (u0, u1)
            for cur_st in (0, 1):
                best_cost = 1e18
                best_prev = 0
                for prev_st in (0, 1):
                    switch_pen = 0.8 if prev_st != cur_st else 0.0
                    phys_cost = 0.0
                    if pa_e and pb_e and pa_s and pb_s:
                        ea = pa_e if prev_st == 0 else pb_e
                        eb = pb_e if prev_st == 0 else pa_e
                        sa = pa_s if cur_st == 0 else pb_s
                        sb = pb_s if cur_st == 0 else pa_s
                        sa_alt = pb_s if cur_st == 0 else pa_s
                        sb_alt = pa_s if cur_st == 0 else pb_s
                        d_trans = float(
                            np.hypot(ea.court_xy[0] - sa.court_xy[0], ea.court_xy[1] - sa.court_xy[1])
                            + np.hypot(eb.court_xy[0] - sb.court_xy[0], eb.court_xy[1] - sb.court_xy[1])
                        )
                        d_alt = float(
                            np.hypot(ea.court_xy[0] - sa_alt.court_xy[0], ea.court_xy[1] - sa_alt.court_xy[1])
                            + np.hypot(eb.court_xy[0] - sb_alt.court_xy[0], eb.court_xy[1] - sb_alt.court_xy[1])
                        )
                        phys_cost = float(np.clip(0.35 * (d_trans - d_alt), -1.5, 1.5))
                    tot = dp[k - 1, prev_st] + switch_pen + phys_cost + unary[cur_st]
                    if tot < best_cost:
                        best_cost = tot
                        best_prev = prev_st
                dp[k, cur_st] = best_cost
                back[k, cur_st] = best_prev

        states = [0] * n_seg
        states[-1] = int(np.argmin(dp[-1]))
        for k in range(n_seg - 2, -1, -1):
            states[k] = int(back[k + 1, states[k + 1]])

        # 5. Propagate segment states across frames and mark swap-boundary transition gaps occluded
        frame_state = [0] * n_frames
        mark_occluded = [False] * n_frames

        for t in range(0, segments[0][0]):
            frame_state[t] = states[0]
        for k, (s0, s1) in enumerate(segments):
            for t in range(s0, s1 + 1):
                frame_state[t] = states[k]
            if k + 1 < n_seg:
                g0 = s1 + 1
                g1 = segments[k + 1][0]
                if states[k] == states[k + 1]:
                    for t in range(g0, g1):
                        frame_state[t] = states[k]
                else:
                    gap_len = g1 - g0
                    for t in range(g0, g1):
                        frame_state[t] = states[k]
                        if 0 < gap_len <= max_gap_frames:
                            mark_occluded[t] = True
        for t in range(segments[-1][1] + 1, n_frames):
            frame_state[t] = states[-1]

        id_a = _SLOT_IDS[slot_a]
        id_b = _SLOT_IDS[slot_b]
        for t in range(n_frames):
            pa, pb = slot_pairs[t]
            if frame_state[t] == 1:
                if pa is not None:
                    pa.slot_label = slot_b
                    pa.track_id = id_b
                if pb is not None:
                    pb.slot_label = slot_a
                    pb.track_id = id_a
                if depth_unrel is not None and t < len(depth_unrel):
                    has_a = slot_a in depth_unrel[t]
                    has_b = slot_b in depth_unrel[t]
                    depth_unrel[t].discard(slot_a)
                    depth_unrel[t].discard(slot_b)
                    if has_a:
                        depth_unrel[t].add(slot_b)
                    if has_b:
                        depth_unrel[t].add(slot_a)
            if mark_occluded[t]:
                if pa is not None:
                    pa.is_occluded = True
                if pb is not None:
                    pb.is_occluded = True

    return out, depth_unrel


def verify_and_fix_team_swaps(
    frame_players: list[FramePlayers],
    frame_hists: list[dict[str, np.ndarray]] | None = None,
    team_anchors: dict[str, np.ndarray] | None = None,
    max_gap_frames: int = 90,
    frame_depth_unreliable: list[set[str]] | None = None,
) -> list[FramePlayers]:
    """Use 2-state Viterbi DP over clean appearance segments to detect and repair teammate ID swaps."""
    fixed, _ = _verify_and_fix_team_swaps_impl(
        frame_players,
        frame_hists=frame_hists,
        team_anchors=team_anchors,
        max_gap_frames=max_gap_frames,
        frame_depth_unreliable=frame_depth_unreliable,
    )
    return fixed


def interpolate_player_gaps(
    frame_players: list[FramePlayers],
    max_gap_frames: int = 75,
) -> list[FramePlayers]:
    """Bidirectionally interpolate occluded/missing player frames between real detections."""
    if not frame_players:
        return frame_players

    out = [fp.model_copy(deep=True) for fp in frame_players]
    for slot_label, track_id in _SLOT_IDS.items():
        team: TeamSide = "near" if slot_label.startswith("Near") else "far"
        real_indices: list[int] = []
        for idx, fp in enumerate(out):
            match = next((p for p in fp.players if p.slot_label == slot_label and not p.is_occluded), None)
            if match is not None:
                real_indices.append(idx)

        for k in range(len(real_indices) - 1):
            i0 = real_indices[k]
            i1 = real_indices[k + 1]
            gap = i1 - i0 - 1
            if gap <= 0 or gap > max_gap_frames:
                continue

            p0 = next(p for p in out[i0].players if p.slot_label == slot_label)
            p1 = next(p for p in out[i1].players if p.slot_label == slot_label)
            dt = max(1e-3, out[i1].timestamp_s - out[i0].timestamp_s)
            spd = float(
                np.hypot(p1.court_xy[0] - p0.court_xy[0], p1.court_xy[1] - p0.court_xy[1]) / dt
            )
            spd = min(11.0, spd)

            for step in range(1, gap + 1):
                alpha = step / (gap + 1)
                idx = i0 + step
                ix = p0.court_xy[0] + alpha * (p1.court_xy[0] - p0.court_xy[0])
                iy = p0.court_xy[1] + alpha * (p1.court_xy[1] - p0.court_xy[1])
                ibbox = tuple(
                    round(p0.bbox_xyxy[d] + alpha * (p1.bbox_xyxy[d] - p0.bbox_xyxy[d]), 2)
                    for d in range(4)
                )
                interp_det = PlayerDetection(
                    track_id=track_id,
                    team=team,
                    slot_label=slot_label,
                    bbox_xyxy=ibbox,  # type: ignore[arg-type]
                    confidence=round(0.5 * min(p0.confidence, p1.confidence), 4),
                    keypoints_xyc=[],
                    court_xy=(round(ix, 3), round(iy, 3)),
                    speed_mps=round(spd, 3),
                    wrist_height_m=None,
                    is_occluded=True,
                )
                existing_idx = next(
                    (pi for pi, p in enumerate(out[idx].players) if p.slot_label == slot_label),
                    None,
                )
                if existing_idx is not None:
                    out[idx].players[existing_idx] = interp_det
                else:
                    out[idx].players.append(interp_det)

    return out


def _hampel_1d(values: np.ndarray, window: int, min_thresh: float, n_sigmas: float) -> np.ndarray:
    n = len(values)
    if n < 3 or window < 3:
        return values.copy()
    hw = window // 2
    filtered = values.copy()
    for i in range(n):
        lo = max(0, i - hw)
        hi = min(n, i + hw + 1)
        seg = values[lo:hi]
        med = float(np.median(seg))
        mad = float(np.median(np.abs(seg - med)))
        thresh = max(min_thresh, n_sigmas * 1.4826 * mad)
        if abs(float(values[i]) - med) > thresh:
            filtered[i] = med
    return filtered


def _savgol_1d(values: np.ndarray, window: int, polyorder: int = 2) -> np.ndarray:
    n = len(values)
    w = min(window, n if n % 2 == 1 else n - 1)
    if w < 5 or w <= polyorder:
        return values
    return savgol_filter(values, window_length=w, polyorder=polyorder, mode="interp")


def _kinematic_smooth_2d(
    xs: np.ndarray,
    ys: np.ndarray,
    boxes: np.ndarray,
    confs: np.ndarray,
    occs: np.ndarray,
    depth_unreliable: np.ndarray,
    calibration: CalibrationData | None,
    ts: np.ndarray,
    sigma_px: float = 3.5,
    sigma_acc: float = 6.5,
    max_speed_mps: float = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Anisotropic perspective-calibrated IRLS kinematic spline smoother with velocity ceiling."""
    n = len(xs)
    if n < 3:
        return xs.copy(), ys.copy()

    non_occ = np.flatnonzero(~occs)
    if len(non_occ) == 0:
        return xs.copy(), ys.copy()
    first_obs = int(non_occ[0])
    last_obs = int(non_occ[-1])

    dt_diffs = np.diff(ts) if len(ts) >= 2 else np.array([1.0 / 30.0])
    dt = float(np.clip(np.median(dt_diffs), 1.0 / 120.0, 0.25))

    sx = np.full(n, 0.06, dtype=np.float64)
    sy = np.full(n, 0.18, dtype=np.float64)
    if calibration is not None:
        for i in range(n):
            u = 0.5 * (boxes[i, 0] + boxes[i, 2])
            v = boxes[i, 3]
            p0 = pixel_to_court_xy(calibration, u, v, 0.0)
            pu = pixel_to_court_xy(calibration, u + 1.0, v, 0.0)
            pv = pixel_to_court_xy(calibration, u, v - 1.0, 0.0)
            if p0 is not None and pu is not None:
                sx[i] = float(np.clip(sigma_px * abs(pu[0] - p0[0]), 0.035, 0.35))
            if p0 is not None and pv is not None:
                sy[i] = float(np.clip(sigma_px * abs(pv[1] - p0[1]), 0.045, 0.70))

    y2 = boxes[:, 3]
    hs = np.maximum(1.0, boxes[:, 3] - boxes[:, 1])
    qx = np.ones(n, dtype=np.float64)
    qy = np.ones(n, dtype=np.float64)

    for i in range(n):
        if occs[i]:
            # Interior occlusion gaps get zero weight; boundary holds keep tiny anchor to avoid drift
            w_occ = 0.0 if first_obs < i < last_obs else 0.02
            qx[i] = w_occ
            qy[i] = w_occ
            continue
        if depth_unreliable[i]:
            qx[i] *= 0.7
            qy[i] *= 0.02
        if confs[i] < 0.55:
            sc = (max(0.05, float(confs[i])) / 0.55) ** 2
            qx[i] *= max(0.25, sc)
            qy[i] *= sc
        lo = max(0, i - 12)
        hi = min(n, i + 13)
        med_h = float(np.median(hs[lo:hi]))
        med_y2 = float(np.median(y2[lo:hi]))
        if med_h > 20.0 and hs[i] < 0.80 * med_h and y2[i] < med_y2 - 7.0:
            qy[i] *= 0.02

    wx0 = qx / (sx ** 2)
    wy0 = qy / (sy ** 2)

    d2 = diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csc") / (dt ** 2)
    l_acc = (d2.T @ d2) / (sigma_acc ** 2)
    d1 = diags([-1.0, 1.0], [0, 1], shape=(n - 1, n), format="csc") / dt
    occ_edge = (occs[:-1] | occs[1:]).astype(np.float64)
    w_tension = (2.5 ** 2) / (sigma_acc ** 2)
    l_occ_tension = d1.T @ diags(occ_edge * w_tension, 0, format="csc") @ d1
    reg = 1e-6 * eye(n, format="csc")

    wx = wx0.copy()
    wy = wy0.copy()
    xh = xs.copy()
    yh = ys.copy()

    for it in range(6):
        ax = diags(wx, 0, format="csc") + l_acc + l_occ_tension + reg
        ay = diags(wy, 0, format="csc") + l_acc + l_occ_tension + reg
        xh = spsolve(ax, wx * xs)
        yh = spsolve(ay, wy * ys)
        rx = np.abs(xh - xs) / sx
        ry = np.abs(yh - ys) / sy
        if it < 3:
            wx = wx0 * np.minimum(1.0, 1.5 / np.maximum(1e-6, rx))
            wy = wy0 * np.minimum(1.0, 1.5 / np.maximum(1e-6, ry))
        else:
            wx = wx0 / (1.0 + (rx / 1.8) ** 2)
            wy = wy0 / (1.0 + (ry / 1.8) ** 2)

    v_pen = np.zeros(n - 1, dtype=np.float64)
    for _ in range(8):
        spd = np.hypot(np.diff(xh) / dt, np.diff(yh) / dt)
        excess = spd > max_speed_mps
        if not np.any(excess):
            break
        v_pen = v_pen + 1.5 * np.where(excess, (spd / max_speed_mps) ** 2, 0.0)
        l_vel = d1.T @ diags(v_pen, 0, format="csc") @ d1
        xh = spsolve(diags(wx, 0, format="csc") + l_acc + l_occ_tension + l_vel + reg, wx * xs)
        yh = spsolve(diags(wy, 0, format="csc") + l_acc + l_occ_tension + l_vel + reg, wy * ys)

    return xh, yh


def smooth_player_trajectories(
    frame_players: list[FramePlayers],
    calibration: CalibrationData | None = None,
    runoff_x_m: float = 0.95,
    runoff_y_m: float = 1.2,
    smooth_window: int = 9,
    hampel_window: int = 7,
    frame_depth_unreliable: list[set[str]] | None = None,
    max_speed_mps: float = 6.0,
    kinematic_sigma_px: float = 3.5,
    kinematic_sigma_acc: float = 6.5,
) -> list[FramePlayers]:
    """Despike and zero-phase smooth player court_xy, bbox_xyxy, and speeds per slot."""
    if not frame_players:
        return []

    out = [fp.model_copy(deep=True) for fp in frame_players]
    n_frames = len(out)

    for slot_label in _SLOT_IDS:
        # Process contiguous sequences where this slot is present
        i = 0
        while i < n_frames:
            match_i = next((p for p in out[i].players if p.slot_label == slot_label), None)
            if match_i is None:
                i += 1
                continue
            run_objs: list[tuple[int, PlayerDetection]] = []
            j = i
            while j < n_frames:
                pj = next((p for p in out[j].players if p.slot_label == slot_label), None)
                if pj is None:
                    break
                run_objs.append((j, pj))
                j += 1
            i = j

            m = len(run_objs)
            if m < 2:
                continue

            xs = np.array([p.court_xy[0] for _, p in run_objs], dtype=np.float64)
            ys = np.array([p.court_xy[1] for _, p in run_objs], dtype=np.float64)
            boxes = np.array([p.bbox_xyxy for _, p in run_objs], dtype=np.float64)
            confs = np.array([p.confidence for _, p in run_objs], dtype=np.float64)
            occs = np.array([p.is_occluded for _, p in run_objs], dtype=bool)
            depth_unrel = np.array(
                [
                    bool(
                        frame_depth_unreliable is not None
                        and idx < len(frame_depth_unreliable)
                        and slot_label in frame_depth_unreliable[idx]
                    )
                    for idx, _ in run_objs
                ],
                dtype=bool,
            )
            ts = np.array([out[idx].timestamp_s for idx, _ in run_objs], dtype=np.float64)

            xs, ys = _kinematic_smooth_2d(
                xs,
                ys,
                boxes,
                confs,
                occs,
                depth_unrel,
                calibration,
                ts,
                sigma_px=kinematic_sigma_px,
                sigma_acc=kinematic_sigma_acc,
                max_speed_mps=max_speed_mps,
            )
            xs = np.clip(xs, -runoff_x_m, COURT_WIDTH_M + runoff_x_m)
            ys = np.clip(ys, -runoff_y_m, COURT_LENGTH_M + runoff_y_m)

            for d in range(4):
                boxes[:, d] = _savgol_1d(
                    _hampel_1d(boxes[:, d], hampel_window, 18.0, 3.5), 5, polyorder=2
                )

            if calibration is not None:
                boxes[:, 0] = np.clip(boxes[:, 0], 0.0, float(calibration.image_width))
                boxes[:, 2] = np.clip(boxes[:, 2], 0.0, float(calibration.image_width))
                boxes[:, 1] = np.clip(boxes[:, 1], 0.0, float(calibration.image_height))
                boxes[:, 3] = np.clip(boxes[:, 3], 0.0, float(calibration.image_height))

            for k, (_, p) in enumerate(run_objs):
                bx1, by1, bx2, by2 = boxes[k]
                if bx2 <= bx1 + 4.0:
                    bx2 = bx1 + 4.0
                if by2 <= by1 + 4.0:
                    by2 = by1 + 4.0
                p.court_xy = (round(float(xs[k]), 3), round(float(ys[k]), 3))
                p.bbox_xyxy = (
                    round(float(bx1), 2),
                    round(float(by1), 2),
                    round(float(bx2), 2),
                    round(float(by2), 2),
                )

                lo = max(0, k - 2)
                hi = min(m - 1, k + 2)
                dt = max(1e-3, float(ts[hi] - ts[lo]))
                dist = float(np.hypot(xs[hi] - xs[lo], ys[hi] - ys[lo]))
                if p.is_occluded and dist < 0.02:
                    p.speed_mps = 0.0
                else:
                    p.speed_mps = round(float(min(max_speed_mps, dist / dt)), 3)

    return out


def refine_player_tracks(
    frame_players: list[FramePlayers],
    calibration: CalibrationData | None = None,
    frame_hists: list[dict[str, np.ndarray]] | None = None,
    team_anchors: dict[str, np.ndarray] | None = None,
    max_gap_frames: int = 90,
    runoff_x_m: float = 0.95,
    runoff_y_m: float = 1.2,
    smooth_window: int = 9,
    hampel_window: int = 7,
    frame_depth_unreliable: list[set[str]] | None = None,
    max_speed_mps: float = 6.0,
    kinematic_sigma_px: float = 3.5,
    kinematic_sigma_acc: float = 6.5,
) -> list[FramePlayers]:
    """Repair teammate ID swaps globally, interpolate occlusion gaps, and smooth trajectories."""
    fixed, fixed_depth_unrel = _verify_and_fix_team_swaps_impl(
        frame_players,
        frame_hists=frame_hists,
        team_anchors=team_anchors,
        max_gap_frames=max_gap_frames,
        frame_depth_unreliable=frame_depth_unreliable,
    )
    bridged = interpolate_player_gaps(fixed, max_gap_frames=max_gap_frames)
    return smooth_player_trajectories(
        bridged,
        calibration=calibration,
        runoff_x_m=runoff_x_m,
        runoff_y_m=runoff_y_m,
        smooth_window=smooth_window,
        hampel_window=hampel_window,
        frame_depth_unreliable=fixed_depth_unrel,
        max_speed_mps=max_speed_mps,
        kinematic_sigma_px=kinematic_sigma_px,
        kinematic_sigma_acc=kinematic_sigma_acc,
    )
