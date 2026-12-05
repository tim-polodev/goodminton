"""Automatic BWF badminton court detection from a median background frame."""

from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import least_squares

from goodminton.calibration.court_model import (
    COURT_KEYPOINTS_3D,
    COURT_LINES_3D,
    X_COORDS,
)
from goodminton.calibration.geometry import (
    _build_K,
    _compute_homography,
    project_3d_to_pixel,
    solve_calibration,
)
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


def _extract_soft_white_mask(frame_bgr: np.ndarray, court_mask: np.ndarray) -> np.ndarray:
    """Extract dual-scale relaxed white line mask capturing faint far-court lines behind the net."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    L = lab[:, :, 0]
    S = hsv[:, :, 1]
    th_small = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    th_big = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19)))
    tophat = np.maximum(th_small, th_big)
    return ((tophat >= 9) & (S < 115) & (L > 72) & (court_mask > 0)).astype(np.uint8) * 255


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
) -> list[tuple[float, float, float, np.ndarray]]:
    """Cluster steep segments by (x_at_ref, slope) and fit quadratic x(y) = a*dy^2 + b*dy + c."""
    cands: list[tuple[float, float, float, dict]] = []
    for x1, y1, x2, y2 in segments:
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length < 24 or abs(dy) < 16:
            continue
        m = dx / dy
        if abs(m) > 2.6:
            continue
        x_at_ref = x1 + m * (y_ref - y1)
        if -0.35 * width <= x_at_ref <= 1.35 * width:
            cands.append((x_at_ref, m, length, {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "len": length}))

    x_tol = min(18.0, max(12.0, width * 0.011))
    m_tol = 0.16
    cands.sort(key=lambda c: c[0])
    clusters: list[list[tuple[float, float, float, dict]]] = []
    for cand in cands:
        best_i, best_d = -1, float("inf")
        for idx, grp in enumerate(clusters):
            ws = [g[2] for g in grp]
            mx = float(np.average([g[0] for g in grp], weights=ws))
            mm = float(np.average([g[1] for g in grp], weights=ws))
            if abs(cand[0] - mx) <= x_tol and abs(cand[1] - mm) <= m_tol:
                d = abs(cand[0] - mx) + 80.0 * abs(cand[1] - mm)
                if d < best_d:
                    best_d, best_i = d, idx
        if best_i >= 0:
            clusters[best_i].append(cand)
        else:
            clusters.append([cand])

    fitted: list[tuple[float, float, float, np.ndarray]] = []
    for grp in clusters:
        total_len = sum(g[2] for g in grp)
        if total_len < 65:
            continue
        ys, xs, ws = [], [], []
        for _, _, _, g in grp:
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
        if span > 160 and len(ys_arr) >= 16:
            coeffs = np.polyfit(ys_arr, xs_arr, 2, w=ws_arr)
            if abs(coeffs[0]) > 2e-3:
                lin = np.polyfit(ys_arr, xs_arr, 1, w=ws_arr)
                coeffs = np.array([0.0, float(lin[0]), float(lin[1])])
        else:
            lin = np.polyfit(ys_arr, xs_arr, 1, w=ws_arr)
            coeffs = np.array([0.0, float(lin[0]), float(lin[1])])
        x_center = float(coeffs[2])
        slope_ref = float(coeffs[1])
        fitted.append((total_len, x_center, slope_ref, coeffs))

    # Merge longitudinal curves only if BOTH x and slope are very close
    fitted.sort(key=lambda t: t[1])
    merged: list[tuple[float, float, float, np.ndarray]] = []
    for total_len, x_c, m_c, coeffs in fitted:
        if merged and abs(merged[-1][1] - x_c) <= 15.0 and abs(merged[-1][2] - m_c) <= 0.12:
            prev_len, prev_xc, prev_mc, prev_c = merged[-1]
            w_sum = prev_len + total_len
            merged[-1] = (
                w_sum,
                (prev_len * prev_xc + total_len * x_c) / w_sum,
                (prev_len * prev_mc + total_len * m_c) / w_sum,
                (prev_len * prev_c + total_len * coeffs) / w_sum,
            )
        else:
            merged.append((total_len, x_c, m_c, coeffs))

    # Keep up to 10 strongest curves, ordered left-to-right at y_ref
    merged.sort(key=lambda t: t[0], reverse=True)
    top = merged[:10]
    top.sort(key=lambda t: t[1])
    return top


def _select_longitudinal_groups(
    long_lines: list[tuple[float, float, float, np.ndarray]], width: int
) -> list[tuple[float, list[str], list[tuple[float, float, float, np.ndarray]]]]:
    """Select candidate longitudinal line groups obeying BWF spacing & perspective convergence."""
    groups: list[tuple[float, list[str], list[tuple[float, float, float, np.ndarray]]]] = []
    n = len(long_lines)

    # 1. Primary 5-line BWF groups [dl, sl, c, sr, dr]
    if n >= 5:
        for idxs in combinations(range(n), 5):
            sub = [long_lines[i] for i in idxs]
            xs = np.array([s[1] for s in sub], dtype=np.float64)
            ms = np.array([s[2] for s in sub], dtype=np.float64)
            lens = np.array([s[0] for s in sub], dtype=np.float64)
            span = float(xs[4] - xs[0])
            if span < 0.22 * width:
                continue
            r_l = float((xs[1] - xs[0]) / span)
            r_c = float((xs[2] - xs[0]) / span)
            r_r = float((xs[4] - xs[3]) / span)
            if not (0.03 <= r_l <= 0.16 and 0.03 <= r_r <= 0.16 and abs(r_l - r_r) <= 0.065):
                continue
            if not (0.36 <= r_c <= 0.64):
                continue
            lin = np.polyfit(xs, ms, 1)
            if lin[0] <= 1e-4:
                continue
            slope_err = float(np.sqrt(np.mean((np.polyval(lin, xs) - ms) ** 2)))
            if slope_err > 0.22:
                continue
            ratio_err = abs(r_l - 0.0754) + abs(r_r - 0.0754) + abs(r_c - 0.5)
            score = ratio_err * 20.0 + slope_err * 5.0 - 0.15 * float(np.log1p(np.sum(lens)))
            groups.append((score, _LONG_NAMES, sub))

    # 2. Fallbacks for tightly cropped portrait views where outer lines leave the frame
    if not groups and n >= 4:
        for idxs in combinations(range(n), 4):
            sub = [long_lines[i] for i in idxs]
            xs = np.array([s[1] for s in sub], dtype=np.float64)
            ms = np.array([s[2] for s in sub], dtype=np.float64)
            lin = np.polyfit(xs, ms, 1)
            if lin[0] <= 1e-4:
                continue
            slope_err = float(np.sqrt(np.mean((np.polyval(lin, xs) - ms) ** 2)))
            if slope_err > 0.25:
                continue
            for names in (["dl", "sl", "sr", "dr"], ["dl", "sl", "c", "sr"], ["sl", "c", "sr", "dr"]):
                groups.append((1.0 + slope_err, names, sub))

    if not groups and n >= 3:
        for idxs in combinations(range(n), 3):
            sub = [long_lines[i] for i in idxs]
            xs = np.array([s[1] for s in sub], dtype=np.float64)
            ms = np.array([s[2] for s in sub], dtype=np.float64)
            lin = np.polyfit(xs, ms, 1)
            if lin[0] <= 1e-4:
                continue
            for names in (["sl", "c", "sr"], ["dl", "c", "dr"]):
                groups.append((2.0, names, sub))

    groups.sort(key=lambda g: g[0])
    return groups[:3]


def _fit_transverse_curves(
    segments: np.ndarray,
    x_ref: float,
    y_ref: float,
    height: int,
    left_coeffs: np.ndarray | None = None,
    right_coeffs: np.ndarray | None = None,
) -> list[tuple[float, np.ndarray, float, float]]:
    """Cluster horizontal-ish segments inside court trapezoid and fit y(x) = a*dx^2 + b*dx + c."""
    cands: list[tuple[float, dict]] = []
    for x1, y1, x2, y2 in segments:
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length < 22 or abs(dx) < 18:
            continue
        if abs(dy / dx) > 0.25:
            continue
        xm = 0.5 * (x1 + x2)
        ym = 0.5 * (y1 + y2)
        if left_coeffs is not None and right_coeffs is not None:
            dy_r = ym - y_ref
            x_left = float(left_coeffs[0] * dy_r * dy_r + left_coeffs[1] * dy_r + left_coeffs[2])
            x_right = float(right_coeffs[0] * dy_r * dy_r + right_coeffs[1] * dy_r + right_coeffs[2])
            if x_right > x_left + 40.0 and (xm < x_left - 25.0 or xm > x_right + 25.0):
                continue
        slope = dy / dx
        y_at_ref = ym + slope * (x_ref - xm) * 0.4  # partial extrapolation for clustering
        cands.append((y_at_ref, {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "len": length}))

    clusters = _cluster_1d(cands, tol=max(6.0, height * 0.0065))
    fitted: list[tuple[float, float, np.ndarray, float, float]] = []
    for grp in clusters:
        total_len = sum(g["len"] for g in grp)
        if total_len < 55:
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
        xmin_rel, xmax_rel = float(np.min(xs_arr)), float(np.max(xs_arr))
        span = xmax_rel - xmin_rel
        if span < 75:
            continue
        # Fit quadratic only when segments bracket x_ref on both sides
        if span > 220 and xmin_rel < -50.0 and xmax_rel > 50.0 and len(xs_arr) >= 16:
            coeffs = np.polyfit(xs_arr, ys_arr, 2, w=ws_arr)
            if abs(coeffs[0]) > 5e-4:
                lin = np.polyfit(xs_arr, ys_arr, 1, w=ws_arr)
                coeffs = np.array([0.0, float(lin[0]), float(lin[1])])
        else:
            lin = np.polyfit(xs_arr, ys_arr, 1, w=ws_arr)
            coeffs = np.array([0.0, float(lin[0]), float(lin[1])])
        y_center = float(np.average(ys_arr, weights=ws_arr))
        fitted.append((total_len, y_center, coeffs, xmin_rel + x_ref, xmax_rel + x_ref))

    # Post-merge curves only within tight Y tolerance so close far-court lines stay separate
    merge_tol = max(8.0, height * 0.008)
    fitted.sort(key=lambda t: t[1], reverse=True)
    merged: list[tuple[float, float, np.ndarray, float, float]] = []
    for total_len, y_c, coeffs, xlo, xhi in fitted:
        if merged and abs(merged[-1][1] - y_c) <= merge_tol:
            prev_len, prev_yc, prev_c, prev_xlo, prev_xhi = merged[-1]
            w_sum = prev_len + total_len
            merged[-1] = (
                w_sum,
                (prev_len * prev_yc + total_len * y_c) / w_sum,
                (prev_len * prev_c + total_len * coeffs) / w_sum,
                min(prev_xlo, xlo),
                max(prev_xhi, xhi),
            )
        else:
            merged.append((total_len, y_c, coeffs, xlo, xhi))

    # Keep up to 7 strongest curves, ordered bottom-to-top (near-to-far)
    merged.sort(key=lambda t: t[0], reverse=True)
    top = merged[:7]
    top.sort(key=lambda t: t[1], reverse=True)
    return [(y_c, coeffs, xlo, xhi) for _, y_c, coeffs, xlo, xhi in top]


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


def _is_distortion_monotonic(cal: CalibrationData) -> bool:
    """Check that radial distortion does not fold over within the visible frame."""
    fx = float(cal.camera_matrix[0][0])
    w, h = cal.image_width, cal.image_height
    k1, k2 = float(cal.dist_coeffs[0]), float(cal.dist_coeffs[1])
    r_max = 1.15 * float(np.hypot(0.5 * w, 0.5 * h)) / max(1.0, fx)
    r2 = np.linspace(0.0, r_max * r_max, 25)
    deriv = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * (r2 ** 2)
    scale = 1.0 + k1 * r2 + k2 * (r2 ** 2)
    return bool(np.all(deriv > 0.15) and np.all(scale > 0.25))


def _score_calibration_image_support(
    cal: CalibrationData,
    white_mask: np.ndarray,
    soft_white_dil: np.ndarray,
    img_w: int,
    img_h: int,
) -> float:
    """Score calibration by full-court white-line coverage, recall, and green-floor negatives."""
    if not _is_distortion_monotonic(cal):
        return -1.0

    long_scores: list[float] = []
    trans_scores: list[float] = []
    proj_mask = np.zeros((img_h, img_w), dtype=np.uint8)

    for p0, p1 in COURT_LINES_3D:
        is_trans = abs(p0[1] - p1[1]) < 1e-3
        t = np.linspace(0.0, 1.0, 48)[:, None]
        pts3 = (1.0 - t) * np.asarray(p0)[None, :] + t * np.asarray(p1)[None, :]
        pts2 = project_3d_to_pixel(cal, pts3)
        in_b = (
            (pts2[:, 0] >= 5)
            & (pts2[:, 0] < img_w - 5)
            & (pts2[:, 1] >= 5)
            & (pts2[:, 1] < img_h - 5)
        )
        if np.sum(in_b) >= 6:
            u = np.round(pts2[in_b, 0]).astype(int)
            v = np.round(pts2[in_b, 1]).astype(int)
            cov = float((soft_white_dil[v, u] > 0).mean())
            (trans_scores if is_trans else long_scores).append(cov)
        valid_pts = pts2[in_b]
        if len(valid_pts) >= 2:
            cv2.polylines(proj_mask, [np.round(valid_pts).astype(np.int32)], False, 255, thickness=15)

    if not long_scores or not trans_scores:
        return -1.0

    w_tot = int(np.count_nonzero(white_mask))
    recall = float(np.count_nonzero((white_mask > 0) & (proj_mask > 0)) / max(1, w_tot))

    # Center service line stops at short service lines: X=3.05, Y in [5.1, 8.3] must be green
    t_gap = np.linspace(5.1, 8.3, 24)
    gap_pts3 = np.column_stack([np.full_like(t_gap, 3.05), t_gap, np.zeros_like(t_gap)])
    gap_pts2 = project_3d_to_pixel(cal, gap_pts3)
    in_g = (
        (gap_pts2[:, 0] >= 5)
        & (gap_pts2[:, 0] < img_w - 5)
        & (gap_pts2[:, 1] >= 5)
        & (gap_pts2[:, 1] < img_h - 5)
    )
    gap_white = (
        float(
            (
                soft_white_dil[
                    np.round(gap_pts2[in_g, 1]).astype(int),
                    np.round(gap_pts2[in_g, 0]).astype(int),
                ]
                > 0
            ).mean()
        )
        if np.any(in_g)
        else 0.0
    )

    neg_pts3 = np.asarray([(xn, yn, 0.0) for xn in (1.75, 4.35) for yn in (2.5, 6.7, 10.6)])
    neg_pts2 = project_3d_to_pixel(cal, neg_pts3)
    in_n = (
        (neg_pts2[:, 0] >= 5)
        & (neg_pts2[:, 0] < img_w - 5)
        & (neg_pts2[:, 1] >= 5)
        & (neg_pts2[:, 1] < img_h - 5)
    )
    neg_white = (
        float(
            (
                soft_white_dil[
                    np.round(neg_pts2[in_n, 1]).astype(int),
                    np.round(neg_pts2[in_n, 0]).astype(int),
                ]
                > 0
            ).mean()
        )
        if np.any(in_n)
        else 0.0
    )

    return (
        0.45 * float(np.mean(trans_scores))
        + 0.30 * float(np.mean(long_scores))
        + 0.40 * recall
        - 0.50 * gap_white
        - 0.30 * neg_white
    )


def _refine_keypoints_to_lines(
    soft_white_mask: np.ndarray, cal: CalibrationData, img_w: int, img_h: int
) -> dict[str, tuple[float, float]]:
    """Refine visible court intersections by snapping projected points safely inside neighbor spacing."""
    refined: dict[str, tuple[float, float]] = dict(cal.keypoints_2d)
    ys, xs = np.nonzero(soft_white_mask)
    if xs.size < 50:
        return refined

    pts_white = np.column_stack([xs, ys]).astype(np.float64)
    floor_names = [name for name, pt3 in COURT_KEYPOINTS_3D.items() if pt3[2] <= 0.01]
    floor_proj = project_3d_to_pixel(
        cal, np.array([COURT_KEYPOINTS_3D[name] for name in floor_names], dtype=np.float64)
    )

    for idx, name in enumerate(floor_names):
        u, v = float(floor_proj[idx, 0]), float(floor_proj[idx, 1])
        if not (20 <= u <= img_w - 20 and 20 <= v <= img_h - 20):
            continue
        dists = np.linalg.norm(floor_proj - floor_proj[idx], axis=1)
        dists[idx] = float("inf")
        rad = min(12.0, max(4.0, 0.32 * float(np.min(dists))))
        d2 = (pts_white[:, 0] - u) ** 2 + (pts_white[:, 1] - v) ** 2
        near = pts_white[d2 <= rad * rad]
        if near.shape[0] >= 6:
            med_u, med_v = np.median(near, axis=0)
            if np.hypot(med_u - u, med_v - v) <= 0.75 * rad:
                refined[name] = (round(float(med_u), 2), round(float(med_v), 2))
    return refined


def _refine_with_line_samples(
    cal: CalibrationData,
    keypoints_2d: dict[str, tuple[float, float]],
    soft_white_mask: np.ndarray,
    img_w: int,
    img_h: int,
) -> CalibrationData:
    """Jointly optimize calibration on keypoints and foreground longitudinal line samples."""
    valid_names = [k for k in keypoints_2d if k in COURT_KEYPOINTS_3D]
    if len(valid_names) < 6:
        return cal

    ys, xs = np.nonzero(soft_white_mask)
    if xs.size < 50:
        return solve_calibration(keypoints_2d, (img_w, img_h), method="auto", optimize_intrinsics=True)

    pts_white = np.column_stack([xs, ys]).astype(np.float64)
    extra_obj: list[list[float]] = []
    extra_img: list[list[float]] = []
    for l_name, x_m in X_COORDS.items():
        y_samples = [1.5, 2.5, 3.5, 5.7, 7.7, 10.5] if l_name != "c" else [1.5, 2.5, 3.5, 10.5]
        for y_m in y_samples:
            uv = project_3d_to_pixel(cal, np.array([[x_m, y_m, 0.0]], dtype=np.float64))[0]
            u, v = float(uv[0]), float(uv[1])
            if not (20 <= u <= img_w - 20 and 20 <= v <= img_h - 20):
                continue
            band = pts_white[
                (np.abs(pts_white[:, 1] - v) <= 4.0) & (np.abs(pts_white[:, 0] - u) <= 18.0)
            ]
            if band.shape[0] >= 5:
                extra_obj.append([x_m, y_m, 0.0])
                extra_img.append([float(np.median(band[:, 0])), v])

    obj_kp = np.array([COURT_KEYPOINTS_3D[k] for k in valid_names], dtype=np.float64)
    img_kp = np.array([keypoints_2d[k] for k in valid_names], dtype=np.float64)
    extra_obj_arr = np.array(extra_obj, dtype=np.float64) if extra_obj else np.zeros((0, 3))
    extra_img_arr = np.array(extra_img, dtype=np.float64) if extra_img else np.zeros((0, 2))

    x0 = np.array(
        [
            np.log(float(cal.camera_matrix[0][0])),
            float(cal.dist_coeffs[0]),
            float(cal.dist_coeffs[1]),
            *cal.rvec,
            *cal.tvec,
        ],
        dtype=np.float64,
    )
    lb = np.array(
        [np.log(0.25 * max(img_w, img_h)), -0.55, -0.02, -np.pi * 2, -np.pi * 2, -np.pi * 2, -30.0, -30.0, -30.0]
    )
    ub = np.array(
        [np.log(3.5 * max(img_w, img_h)), 0.25, 0.35, np.pi * 2, np.pi * 2, np.pi * 2, 30.0, 30.0, 50.0]
    )
    x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)

    def residuals(params: np.ndarray) -> np.ndarray:
        fx = float(np.exp(params[0]))
        k1, k2 = float(params[1]), float(params[2])
        rv = params[3:6].reshape(3, 1)
        tv = params[6:9].reshape(3, 1)
        K = _build_K(fx, img_w, img_h)
        dist = np.array([k1, k2, 0.0, 0.0, 0.0], dtype=np.float64)
        proj_kp, _ = cv2.projectPoints(obj_kp, rv, tv, K, dist)
        res_list = [(proj_kp.reshape(-1, 2) - img_kp).reshape(-1)]
        if len(extra_obj_arr) > 0:
            proj_ex, _ = cv2.projectPoints(extra_obj_arr, rv, tv, K, dist)
            res_list.append(0.8 * (proj_ex.reshape(-1, 2)[:, 0] - extra_img_arr[:, 0]))
        res_list.append(np.array([k1 * 4.0, k2 * 12.0], dtype=np.float64))
        return np.concatenate(res_list)

    res = least_squares(residuals, x0, bounds=(lb, ub), loss="soft_l1", f_scale=4.0, max_nfev=300)
    fx_opt = float(np.exp(res.x[0]))
    k1_opt, k2_opt = float(res.x[1]), float(res.x[2])
    rv_opt = res.x[3:6].reshape(3, 1)
    tv_opt = res.x[6:9].reshape(3, 1)
    K_opt = _build_K(fx_opt, img_w, img_h)
    dist_opt = np.array([k1_opt, k2_opt, 0.0, 0.0, 0.0], dtype=np.float64)

    proj_final, _ = cv2.projectPoints(obj_kp, rv_opt, tv_opt, K_opt, dist_opt)
    pt_errs = np.linalg.norm(proj_final.reshape(-1, 2) - img_kp, axis=1)
    rms_err = float(np.sqrt(np.mean(pt_errs ** 2)))

    return CalibrationData(
        image_width=img_w,
        image_height=img_h,
        camera_matrix=K_opt.tolist(),
        dist_coeffs=dist_opt.tolist(),
        rvec=rv_opt.reshape(3).tolist(),
        tvec=tv_opt.reshape(3).tolist(),
        homography_court_to_img=_compute_homography(K_opt, rv_opt, tv_opt),
        keypoints_2d={
            k: (round(float(keypoints_2d[k][0]), 2), round(float(keypoints_2d[k][1]), 2))
            for k in valid_names
        },
        reprojection_error_px=round(rms_err, 3),
        per_point_errors_px={n: round(float(e), 3) for n, e in zip(valid_names, pt_errs)},
        method="auto",
    )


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


def _camera_in_court_bounds(cal: CalibrationData) -> bool:
    R, _ = cv2.Rodrigues(np.asarray(cal.rvec, dtype=np.float64))
    cam_pos = -(R.T @ np.asarray(cal.tvec, dtype=np.float64))
    return bool(0.4 <= cam_pos[2] <= 12.0 and -12.0 <= cam_pos[1] <= 2.0 and -4.5 <= cam_pos[0] <= 10.6)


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
    # Evaluate longitudinal lines at mid-court where all 5 lines remain cleanly separated
    y_ref = 0.50 * y_min + 0.50 * y_max
    x_ref_init = float(np.median(xs_mask))

    white_mask = _extract_white_line_mask(median_frame_bgr, court_mask)
    soft_white_mask = _extract_soft_white_mask(median_frame_bgr, court_mask)
    soft_white_dil = cv2.dilate(soft_white_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    raw_segs = cv2.HoughLinesP(
        white_mask,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=25,
        minLineLength=24,
        maxLineGap=16,
    )
    if raw_segs is None:
        return {}, None, {"status": "no_line_segments_found"}
    segments = raw_segs.reshape(-1, 4)

    long_lines = _fit_longitudinal_lines(segments, y_ref=y_ref, width=w)
    long_groups = _select_longitudinal_groups(long_lines, width=w)
    tc_init = _fit_transverse_curves(segments, x_ref=x_ref_init, y_ref=y_ref, height=h)

    diag: dict = {
        "n_segments": int(len(segments)),
        "n_long_lines": len(long_lines),
        "n_long_groups": len(long_groups),
        "n_trans_curves": len(tc_init),
        "y_ref": round(float(y_ref), 1),
        "x_ref": round(float(x_ref_init), 1),
    }

    if not long_groups or len(tc_init) < 2:
        return {}, None, {**diag, "status": "insufficient_lines"}

    # Stage 1: planar PnP screening across BWF longitudinal groups and transverse subsets
    prelim_by_k: dict[
        int, list[tuple[float, float, CalibrationData, dict[str, tuple[float, float]], tuple[float, ...] | None]]
    ] = {}

    for _, l_names, l_sub in long_groups:
        x_ref = 0.5 * (l_sub[0][1] + l_sub[-1][1])
        trans_curves = _fit_transverse_curves(
            segments,
            x_ref=x_ref,
            y_ref=y_ref,
            height=h,
            left_coeffs=l_sub[0][3],
            right_coeffs=l_sub[-1][3],
        )
        if len(trans_curves) < 2:
            continue

        k_sizes = sorted({min(len(trans_curves), 4), min(len(trans_curves), 3), min(len(trans_curves), 2)}, reverse=True)
        for k in k_sizes:
            if k < 2:
                continue
            for tc_idx in combinations(range(len(trans_curves)), k):
                sub_tc = [trans_curves[i] for i in tc_idx]
                if sub_tc[0][0] - sub_tc[-1][0] < 0.04 * h:
                    continue
                for t_combo in combinations(range(len(_TRANS_NAMES)), k):
                    t_names = [_TRANS_NAMES[i] for i in t_combo]
                    cand_kps: dict[str, tuple[float, float]] = {}
                    for ti, t_name in enumerate(t_names):
                        _, t_coeffs, xlo, xhi = sub_tc[ti]
                        pad = 160.0 if (xhi - xlo) >= 0.30 * w else 90.0
                        for li, l_name in enumerate(l_names):
                            _, _, _, l_coeffs = l_sub[li]
                            inter = _intersect_curves(l_coeffs, t_coeffs, y_ref, x_ref)
                            if inter is None:
                                continue
                            ix, iy = inter
                            if 5 <= ix <= w - 5 and 5 <= iy <= h - 5 and (xlo - pad <= ix <= xhi + pad):
                                cand_kps[f"{t_name}_{l_name}"] = (ix, iy)

                    if len(cand_kps) < 6:
                        continue

                    scales_try: tuple[tuple[float, ...] | None, ...] = (
                        ((0.46,), (0.68,), (0.95,)) if k == 2 else (None,)
                    )
                    best_local: tuple[
                        float, float, CalibrationData, dict[str, tuple[float, float]], tuple[float, ...] | None
                    ] | None = None
                    for sc in scales_try:
                        try:
                            cal = solve_calibration(
                                cand_kps,
                                (w, h),
                                method="auto",
                                optimize_intrinsics=False,
                                focal_scales=sc,
                            )
                        except Exception:
                            continue
                        if not _camera_in_court_bounds(cal) or cal.reprojection_error_px >= 48.0:
                            continue
                        img_score = _score_calibration_image_support(cal, white_mask, soft_white_dil, w, h)
                        comb_score = img_score - 0.004 * cal.reprojection_error_px
                        if best_local is None or comb_score > best_local[0]:
                            best_local = (comb_score, img_score, cal, cand_kps, sc)

                    if best_local is not None:
                        prelim_by_k.setdefault(k, []).append(best_local)

    stage2_cands = []
    for k_cands in prelim_by_k.values():
        k_cands.sort(key=lambda item: item[0], reverse=True)
        stage2_cands.extend(k_cands[:4])

    # Stage 2: distortion-aware refinement and image-support verification
    best_cal: CalibrationData | None = None
    best_score = -float("inf")
    best_img_score = -float("inf")

    for _, _, cal1, cand_kps, sc in stage2_cands:
        cals_to_eval = [cal1]
        try:
            cal2 = solve_calibration(
                cand_kps,
                (w, h),
                method="auto",
                optimize_intrinsics=True,
                focal_scales=sc,
            )
            cals_to_eval.append(cal2)
        except Exception:
            pass

        for cal in cals_to_eval:
            if not _camera_in_court_bounds(cal):
                continue
            img_score = _score_calibration_image_support(cal, white_mask, soft_white_dil, w, h)
            if img_score < 0.25:
                continue
            score = img_score - 0.010 * cal.reprojection_error_px
            if score > best_score:
                best_score = score
                best_img_score = img_score
                best_cal = cal

    if best_cal is None:
        return {}, None, {**diag, "status": "no_valid_bwf_assignment"}

    # Stage 3: safe white-line snapping, net-post tops, and longitudinal line anchoring
    refined_kps = _refine_keypoints_to_lines(soft_white_mask, best_cal, w, h)
    net_kps = _detect_net_posts(median_frame_bgr, best_cal, w, h)

    cal_final = best_cal
    final_img_score = best_img_score
    for cand in [{**refined_kps, **net_kps}, refined_kps]:
        if len(cand) < 6:
            continue
        try:
            c_try = _refine_with_line_samples(best_cal, cand, soft_white_mask, w, h)
        except Exception:
            continue
        if not _camera_in_court_bounds(c_try):
            continue
        s_try = _score_calibration_image_support(c_try, white_mask, soft_white_dil, w, h)
        if s_try >= best_img_score - 0.05 and c_try.reprojection_error_px <= 12.0:
            cal_final = c_try
            final_img_score = s_try
            break

    diag["status"] = "ok"
    diag["matched_keypoints"] = len(cal_final.keypoints_2d)
    diag["reprojection_error_px"] = cal_final.reprojection_error_px
    diag["image_support_score"] = round(float(final_img_score), 3)
    return cal_final.keypoints_2d, cal_final, diag
