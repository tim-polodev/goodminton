"""Two-scale court-guided YOLO detector + pose attachment + persistent 4-slot tracker."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from goodminton.calibration.court_model import NET_Y_M
from goodminton.calibration.geometry import pixel_to_court_xy, project_3d_to_pixel
from goodminton.core.config import resolve_torch_device
from goodminton.core.types import CalibrationData, PlayerDetection
from goodminton.players.slot_tracker import (
    DoublesSlotTracker,
    RawPersonDetection,
    _bbox_iou,
)


def _compute_roi(
    cal: CalibrationData,
    pts_3d: list[list[float]],
    w: int,
    h: int,
    pad_x: int = 40,
    pad_y: int = 40,
) -> tuple[int, int, int, int]:
    arr = np.asarray(pts_3d, dtype=np.float64)
    rmat, _ = cv2.Rodrigues(np.asarray(cal.rvec, dtype=np.float64).reshape(3, 1))
    tvec = np.asarray(cal.tvec, dtype=np.float64).reshape(3, 1)
    cam_pts = (rmat @ arr.T + tvec).T
    in_front = cam_pts[:, 2] > 0.25
    if not np.any(in_front):
        return 0, 0, w, h

    proj_front = project_3d_to_pixel(cal, arr[in_front])
    xs: list[float] = [float(v) for v in proj_front[:, 0] if np.isfinite(v)]
    ys: list[float] = [float(v) for v in proj_front[:, 1] if np.isfinite(v)]

    # Probe points behind the camera plane lie on the near edge of the frame;
    # extend the ROI to the left/right/bottom frame border instead of collapsing.
    for pt_3d, ok in zip(arr, in_front):
        if not ok:
            xs.append(0.0 if float(pt_3d[0]) <= 3.05 else float(w))
            ys.append(float(h))

    if not xs or not ys:
        return 0, 0, w, h

    x0 = max(0, int(np.floor(min(xs))) - pad_x)
    x1 = min(w, int(np.ceil(max(xs))) + pad_x)
    y0 = max(0, int(np.floor(min(ys))) - pad_y)
    y1 = min(h, int(np.ceil(max(ys))) + pad_y)
    if (x1 - x0) < 64 or (y1 - y0) < 64:
        return 0, 0, w, h
    return x0, y0, x1, y1


class YoloPosePlayerDetector:
    """Two-scale court-guided person detector with pose attachment and 4-slot tracking."""

    def __init__(
        self,
        det_model_name: str = "yolo11m.pt",
        model_name: str = "yolo11s-pose.pt",
        device: str = "auto",
        conf: float = 0.14,
        iou: float = 0.78,
        imgsz: int = 960,
        far_imgsz: int = 960,
        runoff_x_m: float = 0.95,
        runoff_y_m: float = 1.2,
        max_per_side: int = 2,
        max_occlusion_frames: int = 75,
        model_cache_dir: Path | None = None,
        enable_pose: bool = True,
        use_half: bool = False,
    ) -> None:
        self.det_model_name = det_model_name
        self.pose_model_name = model_name
        self.device = resolve_torch_device(device)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.far_imgsz = far_imgsz
        self.model_cache_dir = model_cache_dir
        self.enable_pose = enable_pose
        self.use_half = bool(use_half)
        self.slot_tracker = DoublesSlotTracker(
            runoff_x_m=runoff_x_m,
            runoff_y_m=runoff_y_m,
            max_per_side=max_per_side,
            max_occlusion_frames=max_occlusion_frames,
        )
        self._det_model = None
        self._pose_model = None
        self._cached_rois: tuple[tuple[int, int, tuple[float, ...]], tuple[int, int, int, int], tuple[int, int, int, int]] | None = None

    def _resolve_model_path(self, name: str) -> str:
        if self.model_cache_dir is not None:
            self.model_cache_dir.mkdir(parents=True, exist_ok=True)
            candidate = self.model_cache_dir / name
            if candidate.exists():
                return str(candidate)
        return name

    def _ensure_models(self):
        if self._det_model is None or (self.enable_pose and self._pose_model is None):
            from ultralytics import YOLO

            if self._det_model is None:
                self._det_model = YOLO(self._resolve_model_path(self.det_model_name))
            if self.enable_pose and self._pose_model is None:
                self._pose_model = YOLO(self._resolve_model_path(self.pose_model_name))
        return self._det_model, (self._pose_model if self.enable_pose else None)

    def _get_rois(
        self, cal: CalibrationData, w: int, h: int
    ) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
        key = (w, h, tuple(round(v, 4) for v in cal.tvec))
        if self._cached_rois is not None and self._cached_rois[0] == key:
            return self._cached_rois[1], self._cached_rois[2]

        court_roi = _compute_roi(
            cal,
            [
                [-1.1, -1.2, 0.0],
                [7.2, -1.2, 0.0],
                [0.0, 0.0, 0.0],
                [6.1, 0.0, 0.0],
                [0.0, 3.35, 0.0],
                [6.1, 3.35, 0.0],
                [-1.1, 14.6, 0.0],
                [7.2, 14.6, 0.0],
                [0.0, 0.0, 2.6],
                [6.1, 0.0, 2.6],
                [6.1, 13.4, 2.6],
            ],
            w,
            h,
            pad_x=40,
            pad_y=40,
        )
        far_roi = _compute_roi(
            cal,
            [
                [-1.1, 6.0, 0.0],
                [7.2, 6.0, 0.0],
                [-1.1, 14.6, 0.0],
                [7.2, 14.6, 0.0],
                [0.0, 6.7, 2.5],
                [6.1, 13.4, 2.5],
            ],
            w,
            h,
            pad_x=45,
            pad_y=45,
        )
        self._cached_rois = (key, court_roi, far_roi)
        return court_roi, far_roi

    def reset(self) -> None:
        self.slot_tracker.reset()
        self._cached_rois = None

    def set_max_per_side(self, max_per_side: int) -> None:
        """Configure max tracked players per court side (1 for singles, 2 for doubles) and reset."""
        self.slot_tracker.max_per_side = max(1, int(max_per_side))
        self.slot_tracker.reset()

    def get_frame_appearance_history(self) -> list[dict[str, np.ndarray]]:
        return self.slot_tracker.get_frame_appearance_history()

    def get_team_anchors(self) -> dict[str, np.ndarray]:
        return self.slot_tracker.get_team_anchors()

    def get_frame_depth_unreliable(self) -> list[set[str]]:
        return self.slot_tracker.get_frame_depth_unreliable()

    @staticmethod
    def _extract_det_list(
        result, ox: int, oy: int, id_offset: int
    ) -> list[RawPersonDetection]:
        if result.boxes is None or len(result.boxes) == 0:
            return []
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        kps_data = (
            result.keypoints.data.cpu().numpy()
            if getattr(result, "keypoints", None) is not None
            and result.keypoints.data is not None
            else None
        )
        out: list[RawPersonDetection] = []
        for i in range(len(boxes)):
            kps: list[tuple[float, float, float]] = []
            if kps_data is not None and i < len(kps_data):
                kps = [
                    (float(p[0]) + ox, float(p[1]) + oy, float(p[2]))
                    for p in kps_data[i]
                ]
            out.append(
                RawPersonDetection(
                    track_id=id_offset + i,
                    bbox_xyxy=(
                        float(boxes[i][0]) + ox,
                        float(boxes[i][1]) + oy,
                        float(boxes[i][2]) + ox,
                        float(boxes[i][3]) + oy,
                    ),
                    confidence=float(confs[i]),
                    keypoints_xyc=kps,
                )
            )
        return out

    @staticmethod
    def _attach_pose_keypoints(
        dets: list[RawPersonDetection], pose_dets: list[RawPersonDetection]
    ) -> None:
        for d in dets:
            best_iou = 0.40
            best_kps: list[tuple[float, float, float]] | None = None
            for pd in pose_dets:
                if not pd.keypoints_xyc:
                    continue
                iou = _bbox_iou(d.bbox_xyxy, pd.bbox_xyxy)
                if iou >= best_iou:
                    best_iou = iou
                    best_kps = pd.keypoints_xyc
            if best_kps is not None:
                d.keypoints_xyc = best_kps

    @staticmethod
    def _suppress_same_person_duplicates(
        dets: list[RawPersonDetection],
    ) -> list[RawPersonDetection]:
        """Remove overlapping nested duplicate boxes on the same person while keeping behind-player boxes."""
        ordered = sorted(dets, key=lambda d: d.confidence, reverse=True)
        kept: list[RawPersonDetection] = []
        for cand in ordered:
            cx1, cy1, cx2, cy2 = cand.bbox_xyxy
            ch = max(1.0, cy2 - cy1)
            dup = False
            for k in kept:
                kx1, ky1, kx2, ky2 = k.bbox_xyxy
                kh = max(1.0, ky2 - ky1)
                iou = _bbox_iou(cand.bbox_xyxy, k.bbox_xyxy)
                # Nested/same-person duplicate: high IoU, OR nearly identical top & horizontal span
                inter_x = max(0.0, min(cx2, kx2) - max(cx1, kx1))
                inter_y = max(0.0, min(cy2, ky2) - max(cy1, ky1))
                min_area = min(max(1.0, (cx2 - cx1) * ch), max(1.0, (kx2 - kx1) * kh))
                overlap_min = (inter_x * inter_y) / min_area
                same_top = abs(cy1 - ky1) <= 0.14 * max(ch, kh)
                if iou >= 0.48 or (overlap_min >= 0.72 and same_top):
                    if not k.keypoints_xyc and cand.keypoints_xyc:
                        k.keypoints_xyc = cand.keypoints_xyc
                    dup = True
                    break
            if not dup:
                kept.append(cand)
        return kept

    @staticmethod
    def _filter_far_roi_dets(
        far_dets: list[RawPersonDetection],
        far_roi: tuple[int, int, int, int],
        frame_h: int,
        cal: CalibrationData,
    ) -> list[RawPersonDetection]:
        """Drop Near-court detections sliced by an internal bottom boundary of `far_roi`."""
        _, _, _, fy1 = far_roi
        kept: list[RawPersonDetection] = []
        for fd in far_dets:
            bx1, _, bx2, by2 = fd.bbox_xyxy
            if fy1 < frame_h - 8 and by2 >= fy1 - 8.0:
                continue
            xy = pixel_to_court_xy(cal, 0.5 * (bx1 + bx2), by2, z=0.0)
            if xy is not None and xy[1] < NET_Y_M - 0.8:
                continue
            kept.append(fd)
        return kept

    @staticmethod
    def _merge_court_and_far(
        court_dets: list[RawPersonDetection],
        far_dets: list[RawPersonDetection],
        cal: CalibrationData,
    ) -> list[RawPersonDetection]:
        # Prefer zoomed far_dets first, then keep non-duplicate court_dets
        merged: list[RawPersonDetection] = list(far_dets)
        for cd in court_dets:
            cx1, _, cx2, cy2 = cd.bbox_xyxy
            c_xy = pixel_to_court_xy(cal, 0.5 * (cx1 + cx2), cy2, z=0.0)
            is_dup = False
            for fd in far_dets:
                if _bbox_iou(cd.bbox_xyxy, fd.bbox_xyxy) > 0.55:
                    fx1, _, fx2, fy2 = fd.bbox_xyxy
                    f_xy = pixel_to_court_xy(cal, 0.5 * (fx1 + fx2), fy2, z=0.0)
                    if c_xy is not None and f_xy is not None:
                        if np.hypot(c_xy[0] - f_xy[0], c_xy[1] - f_xy[1]) < 0.9:
                            is_dup = True
                            # Transfer pose keypoints if court_det had them and far_det didn't
                            if not fd.keypoints_xyc and cd.keypoints_xyc:
                                fd.keypoints_xyc = cd.keypoints_xyc
                            break
                    else:
                        is_dup = True
                        break
            if not is_dup:
                merged.append(cd)
        return merged

    def detect_raw_batch(
        self,
        frames_bgr: list[np.ndarray],
        calibration: CalibrationData,
        include_pose: bool = False,
    ) -> list[list[RawPersonDetection]]:
        """Run batched two-scale person detection (+ optional pose) and return merged raw detections."""
        if not frames_bgr:
            return []
        det_model, pose_model = self._ensure_models()
        h, w = frames_bgr[0].shape[:2]
        court_roi, far_roi = self._get_rois(calibration, w, h)
        cx0, cy0, cx1, cy1 = court_roi
        fx0, fy0, fx1, fy1 = far_roi

        court_crops = [f[cy0:cy1, cx0:cx1] for f in frames_bgr]
        far_crops = [f[fy0:fy1, fx0:fx1] for f in frames_bgr]
        bsz = len(frames_bgr)

        pred_extra = {"half": True} if self.use_half else {}
        res_court_list = det_model.predict(
            court_crops,
            batch=bsz,
            classes=[0],
            conf=self.conf,
            iou=0.50,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
            **pred_extra,
        )
        res_far_list = det_model.predict(
            far_crops,
            batch=bsz,
            classes=[0],
            conf=self.conf,
            iou=0.62,
            imgsz=self.far_imgsz,
            device=self.device,
            verbose=False,
            **pred_extra,
        )
        res_pose_list = None
        if include_pose and self.enable_pose and pose_model is not None:
            res_pose_list = pose_model.predict(
                court_crops,
                batch=bsz,
                classes=[0],
                conf=max(0.15, self.conf),
                iou=0.55,
                imgsz=640,
                device=self.device,
                verbose=False,
                **pred_extra,
            )

        out_raw: list[list[RawPersonDetection]] = []
        for i in range(bsz):
            court_dets = self._suppress_same_person_duplicates(
                self._extract_det_list(res_court_list[i], cx0, cy0, id_offset=0)
            )
            far_dets = self._filter_far_roi_dets(
                self._suppress_same_person_duplicates(
                    self._extract_det_list(res_far_list[i], fx0, fy0, id_offset=100)
                ),
                far_roi,
                h,
                calibration,
            )
            if res_pose_list is not None:
                pose_dets = self._extract_det_list(res_pose_list[i], cx0, cy0, id_offset=200)
                self._attach_pose_keypoints(court_dets, pose_dets)
                self._attach_pose_keypoints(far_dets, pose_dets)
            merged = self._suppress_same_person_duplicates(
                self._merge_court_and_far(court_dets, far_dets, calibration)
            )
            out_raw.append(merged)
        return out_raw

    def detect_batch(
        self,
        frames_bgr: list[np.ndarray],
        frame_indices: list[int],
        timestamps_s: list[float],
        calibration: CalibrationData,
    ) -> list[list[PlayerDetection]]:
        """Run batched two-scale detection + pose attachment and sequentially update slot tracker."""
        if not frames_bgr:
            return []
        merged_batch = self.detect_raw_batch(
            frames_bgr, calibration, include_pose=self.enable_pose
        )
        return [
            self.slot_tracker.update(merged, frames_bgr[i], calibration, timestamps_s[i])
            for i, merged in enumerate(merged_batch)
        ]

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        timestamp_s: float,
        calibration: CalibrationData,
    ) -> list[PlayerDetection]:
        return self.detect_batch([frame_bgr], [frame_idx], [timestamp_s], calibration)[0]
