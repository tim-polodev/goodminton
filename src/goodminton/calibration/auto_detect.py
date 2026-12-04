"""Automatic BWF badminton court detection from a median background frame."""

from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np

from goodminton.calibration.court_model import (
    COURT_KEYPOINTS_3D,
    X_COORDS,
    Y_COORDS,
)
from goodminton.calibration.geometry import project_3d_to_pixel, solve_calibration
from goodminton.core.types import CalibrationData

_LONG_NAMES = ["dl", "sl", "c", "sr", "dr"]
_TRANS_NAMES = ["near_base", "near_long", "near_short", "far_short", "far_long", "far_base"]


def _segment_green_court_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Segment the largest green badminton court mat in HSV space."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    # Green court mat typically H in [35, 98] (OpenCV 0..179), moderate saturation
    mask = cv2.inRange(hsv, np.array([35, 30, 35]), np.array([98, 255, 255]))
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    # Keep the largest connected component (the court surface)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask
    largest_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    court_mask = np.where(labels == largest_idx, 255, 0).astype(np.uint8)
    # Dilate slightly so outer sidelines are preserved inside the ROI
    court_mask = cv2.dilate(court_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21)))
    return court_mask


def _extract_white_line_mask(frame_bgr: np.ndarray, court_mask: np.ndarray) -> np.ndarray:
    """Extract white court lines inside the green court ROI."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    L = lab[:, :, 0]
    S = hsv[:, :, 1]

    # Top-hat enhances thin bright tape regardless of global uneven lighting
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19))
    tophat = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, kernel)

    masked_vals = tophat[court_mask > 0]
    thresh = float(np.percentile(masked_vals, 90)) if masked_vals.size > 0 else 25.0
    thresh = max(16.0, min(thresh, 45.0))

    white_mask = ((tophat >= thresh) & (S < 95) & (L > 110) & (court_mask > 0)).astype(
        np.uint8
    ) * 255
    white_mask = cv2.morphologyEx(
        white_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
    )
    return white_mask


def _cluster_1d(items: list[tuple[float, dict]], tol: float) -> list[list[dict]]:
    if not items:
        return []
    items_sorted = sorted(items, key=lambda x: x[0])
    clusters: list[list[tuple[float, dict]]] = [[items_sorted[0]]]
    for val, obj in items_sorted[1:]:
        mean_val = float(np.mean([v for v, _ in clusters[-1]]))
        if abs(val - mean_val) <= tol:
            clusters[-1].append((val, obj))
        else:
            clusters.append([(val, obj)])
    return [[obj for _, obj in c] for c in clusters]


def _fit_longitudinal_lines(
    segments: np.ndarray, y_ref: float, width: int
) -> list[tuple[float, np.ndarray]]:
    """Cluster steep line segments and fit quadratic x(y) = a*dy^2 + b*dy + c."""
    cands: list[tuple[float, dict]] = []
    for x1, y1, x2, y2 in segments:
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length < 30 or abs(dy) < 20:
            continue
        if abs(dx / dy) > 1.6:
            continue
        m = dx / dy
        b = x1 - m * y1
        x_at_ref = m * y_ref + b
        if -0.25 * width <= x_at_ref <= 1.25 * width:
            cands.append((x_at_ref, {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "len": length}))

    clusters = _cluster_1d(cands, tol=max(20.0, width * 0.028))
    fitted: list[tuple[float, float, np.ndarray]] = []
    for grp in clusters:
        total_len = sum(g["len"] for g in grp)
        if total_len < 70:
            continue
        ys, xs, ws = [], [], []
        for g in grp:
            for t in np.linspace(0.0, 1.0, 8):
                xs.append(g["x1"] + t * (g["x2"] - g["x1"]))
                ys.append(g["y1"] + t * (g["y2"] - g["y1"]) - y_ref)
                ws.append(g["len"] / 8.0)
        ys_arr = np.asarray(ys)
        xs_arr = np.asarray(xs)
        ws_arr = np.asarray(ws)
        span = float(np.max(ys_arr) - np.min(ys_arr))
        if span < 15:
            continue
        if span > 180 and len(ys_arr) >= 16:
            coeffs = np.polyfit(ys_arr, xs_arr, 2, w=ws_arr)
            if abs(coeffs[0]) > 2e-3:
                lin = np.polyfit(ys_arr, xs_arr, 1, w=ws_arr)
                coeffs = np.array([0.0, float(lin[0]), float(lin[1])])
        else:
            lin = np.polyfit(ys_arr, xs_arr, 1, w=ws_arr)
            coeffs = np.array([0.0, float(lin[0]), float(lin[1])])
        x_center = float(coeffs[2])
        fitted.append((total_len, x_center, coeffs))

    # Merge longitudinal curves that are within 20 px at y_ref
    fitted.sort(key=lambda t: t[1])
    merged: list[tuple[float, float, np.ndarray]] = []
    for total_len, x_c, coeffs in fitted:
        if merged and abs(merged[-1][1] - x_c) <= 20.0:
            prev_len, prev_xc, prev_c = merged[-1]
            w_sum = prev_len + total_len
            merged[-1] = (
                w_sum,
                (prev_len * prev_xc + total_len * x_c) / w_sum,
                (prev_len * prev_c + total_len * coeffs) / w_sum,
            )
        else:
            merged.append((total_len, x_c, coeffs))

    # Keep up to 5 strongest curves, ordered left-to-right at y_ref
    merged.sort(key=lambda t: t[0], reverse=True)
    top = merged[:5]
    top.sort(key=lambda t: t[1])
    return [(x_c, coeffs) for _, x_c, coeffs in top]


def _fit_transverse_curves(
    segments: np.ndarray, x_ref: float, height: int
) -> list[tuple[float, np.ndarray]]:
    """Cluster horizontal-ish segments and fit quadratic y(x) = a*dx^2 + b*dx + c."""
    cands: list[tuple[float, dict]] = []
    for x1, y1, x2, y2 in segments:
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length < 28 or abs(dx) < 20:
            continue
        if abs(dy / dx) > 0.25:
            continue
        xm = 0.5 * (x1 + x2)
        ym = 0.5 * (y1 + y2)
        slope = dy / dx
        y_at_ref = ym + slope * (x_ref - xm) * 0.4  # partial extrapolation for clustering
        cands.append((y_at_ref, {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "len": length}))

    clusters = _cluster_1d(cands, tol=max(14.0, height * 0.011))
    fitted: list[tuple[float, float, np.ndarray]] = []
    for grp in clusters:
        total_len = sum(g["len"] for g in grp)
        if total_len < 65:
            continue
        xs, ys, ws = [], [], []
        for g in grp:
            for t in np.linspace(0.0, 1.0, 8):
                xs.append(g["x1"] + t * (g["x2"] - g["x1"]) - x_ref)
                ys.append(g["y1"] + t * (g["y2"] - g["y1"]))
                ws.append(g["len"] / 8.0)
        xs_arr = np.asarray(xs)
        ys_arr = np.asarray(ys)
        ws_arr = np.asarray(ws)
        span = float(np.max(xs_arr) - np.min(xs_arr))
        if span > 180 and len(xs_arr) >= 16:
            coeffs = np.polyfit(xs_arr, ys_arr, 2, w=ws_arr)
            # Reject wild quadratic extrapolations
            if abs(coeffs[0]) > 5e-4:
                coeffs = np.array([0.0, *np.polyfit(xs_arr, ys_arr, 1, w=ws_arr)])
        else:
            lin = np.polyfit(xs_arr, ys_arr, 1, w=ws_arr)
            coeffs = np.array([0.0, float(lin[0]), float(lin[1])])
        y_center = float(coeffs[2])
        fitted.append((total_len, y_center, coeffs))

    # Post-merge curves whose center Y values are within 22 px (e.g. thick white tape edges)
    fitted.sort(key=lambda t: t[1], reverse=True)
    merged: list[tuple[float, float, np.ndarray]] = []
    for total_len, y_c, coeffs in fitted:
        if merged and abs(merged[-1][1] - y_c) <= 22.0:
            prev_len, prev_yc, prev_c = merged[-1]
            w_sum = prev_len + total_len
            merged[-1] = (
                w_sum,
                (prev_len * prev_yc + total_len * y_c) / w_sum,
                (prev_len * prev_c + total_len * coeffs) / w_sum,
            )
        else:
            merged.append((total_len, y_c, coeffs))

    # Keep up to 6 strongest curves, ordered bottom-to-top (near-to-far)
    merged.sort(key=lambda t: t[0], reverse=True)
    top = merged[:6]
    top.sort(key=lambda t: t[1], reverse=True)
    return [(y_c, coeffs) for _, y_c, coeffs in top]


def _intersect_curves(
    long_coeffs: np.ndarray,
    trans_coeffs: np.ndarray,
    y_ref: float,
    x_ref: float,
) -> tuple[float, float] | None:
    """Solve x = al*(y-y_ref)^2 + bl*(y-y_ref) + cl and y = at*(x-x_ref)^2 + bt*(x-x_ref) + ct."""
    al, bl, cl = float(long_coeffs[0]), float(long_coeffs[1]), float(long_coeffs[2])
    at, bt, ct = float(trans_coeffs[0]), float(trans_coeffs[1]), float(trans_coeffs[2])
    y = ct
    for _ in range(10):
        dy = y - y_ref
        x = al * dy * dy + bl * dy + cl
        dx = x - x_ref
        y_new = at * dx * dx + bt * dx + ct
        if abs(y_new - y) < 0.05:
            y = y_new
            break
        y = y_new
    dy = y - y_ref
    x = al * dy * dy + bl * dy + cl
    if not np.isfinite(x) or not np.isfinite(y):
        return None
    return float(x), float(y)


def _assign_longitudinal_indices(n_long: int) -> list[list[str]]:
    if n_long == 5:
        return [_LONG_NAMES]
    if n_long == 4:
        return [
            ["dl", "sl", "sr", "dr"],
            ["dl", "sl", "c", "sr"],
            ["sl", "c", "sr", "dr"],
        ]
    if n_long == 3:
        return [["sl", "c", "sr"], ["dl", "c", "dr"]]
    return []


def _refine_keypoints_to_lines(
    white_mask: np.ndarray, cal: CalibrationData, img_w: int, img_h: int
) -> dict[str, tuple[float, float]]:
    """Refine visible court intersections by snapping projected line segments to white pixels."""
    refined: dict[str, tuple[float, float]] = dict(cal.keypoints_2d)
    ys, xs = np.nonzero(white_mask)
    if xs.size < 50:
        return refined

    pts_white = np.column_stack([xs, ys]).astype(np.float64)
    # Reproject all floor keypoints; keep those inside frame bounds
    for name, pt3 in COURT_KEYPOINTS_3D.items():
        if pt3[2] > 0.01:
            continue
        proj = project_3d_to_pixel(cal, np.array([pt3]))[0]
        u, v = float(proj[0]), float(proj[1])
        if not (25 <= u <= img_w - 25 and 25 <= v <= img_h - 25):
            continue
        d2 = (pts_white[:, 0] - u) ** 2 + (pts_white[:, 1] - v) ** 2
        near = pts_white[d2 <= 18.0 ** 2]
        if near.shape[0] >= 10:
            # Local centroid slightly weighted toward original projection
            med_u, med_v = np.median(near, axis=0)
            if np.hypot(med_u - u, med_v - v) <= 14.0:
                refined[name] = (round(float(med_u), 2), round(float(med_v), 2))
    return refined


def _detect_net_posts(
    frame_bgr: np.ndarray, cal: CalibrationData, img_w: int, img_h: int
) -> dict[str, tuple[float, float]]:
    """Estimate net post tops above net_left_base / net_right_base using white tape detection."""
    extra: dict[str, tuple[float, float]] = {}
    bases = project_3d_to_pixel(
        cal,
        np.array(
            [
                COURT_KEYPOINTS_3D["net_left_base"],
                COURT_KEYPOINTS_3D["net_right_base"],
                COURT_KEYPOINTS_3D["net_left_top"],
                COURT_KEYPOINTS_3D["net_right_top"],
            ]
        ),
    )
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    for idx_top, name in [(2, "net_left_top"), (3, "net_right_top")]:
        u_pred, v_pred = float(bases[idx_top, 0]), float(bases[idx_top, 1])
        if not (15 <= u_pred <= img_w - 15 and 15 <= v_pred <= img_h - 15):
            continue
        # Search for bright horizontal net-tape band near predicted v_pred
        x0 = max(0, int(u_pred) - 10)
        x1 = min(img_w, int(u_pred) + 40) if name == "net_left_top" else min(img_w, int(u_pred) + 10)
        if name == "net_right_top":
            x0 = max(0, int(u_pred) - 40)
        y0 = max(0, int(v_pred) - 35)
        y1 = min(img_h, int(v_pred) + 35)
        patch = lab[y0:y1, x0:x1]
        if patch.size == 0:
            continue
        row_profile = np.mean(patch, axis=1)
        best_row = int(np.argmax(row_profile))
        if row_profile[best_row] > np.median(row_profile) + 18.0:
            extra[name] = (round(u_pred, 2), round(float(y0 + best_row), 2))
    return extra


def auto_detect_court(
    median_frame_bgr: np.ndarray,
) -> tuple[dict[str, tuple[float, float]], CalibrationData | None, dict]:
    """Automatically detect BWF court intersections and solve camera calibration."""
    h, w = median_frame_bgr.shape[:2]
    court_mask = _segment_green_court_mask(median_frame_bgr)
    ys_mask, xs_mask = np.nonzero(court_mask)
    if ys_mask.size < (w * h * 0.03):
        return {}, None, {"status": "no_green_court_found"}

    y_min, y_max = int(np.min(ys_mask)), int(np.max(ys_mask))
    # Evaluate longitudinal lines near upper/mid court where all 5 lines fit inside 9:16 width
    y_ref = 0.72 * y_min + 0.28 * y_max
    x_ref = float(np.median(xs_mask))

    white_mask = _extract_white_line_mask(median_frame_bgr, court_mask)
    raw_segs = cv2.HoughLinesP(
        white_mask,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=30,
        minLineLength=28,
        maxLineGap=16,
    )
    if raw_segs is None:
        return {}, None, {"status": "no_line_segments_found"}
    segments = raw_segs.reshape(-1, 4)

    long_lines = _fit_longitudinal_lines(segments, y_ref=y_ref, width=w)
    trans_curves = _fit_transverse_curves(segments, x_ref=x_ref, height=h)

    diag: dict = {
        "n_segments": int(len(segments)),
        "n_long_lines": len(long_lines),
        "n_trans_curves": len(trans_curves),
        "y_ref": round(float(y_ref), 1),
        "x_ref": round(float(x_ref), 1),
    }

    if len(long_lines) < 3 or len(trans_curves) < 2:
        return {}, None, {**diag, "status": "insufficient_lines"}

    long_assignments = _assign_longitudinal_indices(len(long_lines))
    n_trans = len(trans_curves)

    # Stage 1: fast planar PnP screening across BWF monotonic line assignments
    prelim_cands: list[tuple[float, dict[str, tuple[float, float]]]] = []

    for l_names in long_assignments:
        for t_combo in combinations(range(len(_TRANS_NAMES)), n_trans):
            t_names = [_TRANS_NAMES[i] for i in t_combo]
            cand_kps: dict[str, tuple[float, float]] = {}
            for ti, t_name in enumerate(t_names):
                _, t_coeffs = trans_curves[ti]
                for li, l_name in enumerate(l_names):
                    _, l_coeffs = long_lines[li]
                    inter = _intersect_curves(l_coeffs, t_coeffs, y_ref, x_ref)
                    if inter is None:
                        continue
                    ix, iy = inter
                    if 5 <= ix <= w - 5 and 5 <= iy <= h - 5:
                        cand_kps[f"{t_name}_{l_name}"] = (ix, iy)

            if len(cand_kps) < 6:
                continue

            try:
                cal = solve_calibration(
                    cand_kps, (w, h), method="auto", optimize_intrinsics=False
                )
            except Exception:
                continue

            R, _ = cv2.Rodrigues(np.asarray(cal.rvec))
            cam_pos = -(R.T @ np.asarray(cal.tvec))
            if not (cam_pos[2] > 0.4 and cam_pos[1] < 2.0 and -4.0 <= cam_pos[0] <= 10.1):
                continue

            if cal.reprojection_error_px < 48.0:
                score = cal.reprojection_error_px - 0.5 * len(cand_kps)
                prelim_cands.append((score, cand_kps))

    prelim_cands.sort(key=lambda item: item[0])

    # Stage 2: distortion-aware refinement on top preliminary candidates
    best_cal: CalibrationData | None = None
    best_kps: dict[str, tuple[float, float]] = {}
    best_score = float("inf")
    for _, cand_kps in prelim_cands[:4]:
        try:
            cal = solve_calibration(
                cand_kps, (w, h), method="auto", optimize_intrinsics=True
            )
        except Exception:
            continue
        R, _ = cv2.Rodrigues(np.asarray(cal.rvec))
        cam_pos = -(R.T @ np.asarray(cal.tvec))
        if not (cam_pos[2] > 0.4 and cam_pos[1] < 1.5 and -4.0 <= cam_pos[0] <= 10.1):
            continue
        # Mild preference for physically typical focal lengths & lower RMS
        score = cal.reprojection_error_px - 0.25 * len(cand_kps)
        if cal.reprojection_error_px < 16.0 and score < best_score:
            best_score = score
            best_cal = cal
            best_kps = cand_kps

    if best_cal is None:
        return {}, None, {**diag, "status": "no_valid_bwf_assignment"}

    # Refine with white-line snapping + net tape hint
    refined_kps = _refine_keypoints_to_lines(white_mask, best_cal, w, h)
    net_kps = _detect_net_posts(median_frame_bgr, best_cal, w, h)
    refined_kps.update(net_kps)
    if len(refined_kps) >= 6:
        cal_final = solve_calibration(
            refined_kps, (w, h), method="auto", optimize_intrinsics=True
        )
    else:
        cal_final = best_cal

    diag["status"] = "ok"
    diag["matched_keypoints"] = len(cal_final.keypoints_2d)
    diag["reprojection_error_px"] = cal_final.reprojection_error_px
    return cal_final.keypoints_2d, cal_final, diag
