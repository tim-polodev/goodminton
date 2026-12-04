"""Tests for on-court player filtering and doubles team/slot assignment."""

from __future__ import annotations

import numpy as np

from goodminton.calibration.geometry import project_3d_to_pixel
from goodminton.core.types import FramePlayers
from goodminton.players.court_filter import CourtPlayerFilter, RawPersonDetection
from goodminton.players.detector import YoloPosePlayerDetector
from goodminton.players.slot_tracker import (
    DoublesSlotTracker,
    extract_appearance_descriptor,
    interpolate_player_gaps,
    refine_player_tracks,
)
from tests.test_calibration import make_synthetic_rear_camera_cal


def _make_person(cal, track_id: int, cx: float, cy: float, conf: float = 0.9) -> RawPersonDetection:
    foot = project_3d_to_pixel(cal, np.array([[cx, cy, 0.0]]))[0]
    head = project_3d_to_pixel(cal, np.array([[cx, cy, 1.75]]))[0]
    wrist = project_3d_to_pixel(cal, np.array([[cx, cy, 1.50]]))[0]
    fx, fy = float(foot[0]), float(foot[1])
    hx, hy = float(head[0]), float(head[1])
    wx, wy = float(wrist[0]), float(wrist[1])

    kps = [(0.0, 0.0, 0.0)] * 17
    kps[9] = (wx, wy, 0.9)
    kps[15] = (fx - 8.0, fy, 0.9)
    kps[16] = (fx + 8.0, fy, 0.9)
    bbox = (min(fx, hx) - 25.0, hy, max(fx, hx) + 25.0, fy)
    return RawPersonDetection(track_id=track_id, bbox_xyxy=bbox, confidence=conf, keypoints_xyc=kps)


def test_court_filter_excludes_spectators_and_limits_doubles() -> None:
    cal = make_synthetic_rear_camera_cal()
    flt = CourtPlayerFilter(runoff_x_m=1.0, runoff_y_m=1.5, max_per_side=2)

    raw = [
        _make_person(cal, 1, 1.6, 2.8),   # Near-1
        _make_person(cal, 2, 4.5, 3.0),   # Near-2
        _make_person(cal, 3, 1.8, 10.2),  # Far-1
        _make_person(cal, 4, 4.4, 10.5),  # Far-2
        _make_person(cal, 99, -2.5, 4.5), # Off-court spectator on left bench
        _make_person(cal, 98, 8.2, 7.0),  # Off-court spectator on right
    ]

    kept = flt.filter_frame(raw, cal, timestamp_s=0.0)
    ids = {p.track_id for p in kept}
    assert ids == {1, 2, 3, 4}
    assert len([p for p in kept if p.team == "near"]) == 2
    assert len([p for p in kept if p.team == "far"]) == 2
    for p in kept:
        assert p.wrist_height_m is not None
        assert 1.1 <= p.wrist_height_m <= 1.9


def _paint_person(frame: np.ndarray, bbox: tuple[float, float, float, float], upper_bgr: tuple[int, int, int], lower_bgr: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    ym = (y1 + y2) // 2
    frame[max(0, y1) : max(0, ym), max(0, x1) : max(0, x2)] = upper_bgr
    frame[max(0, ym) : max(0, y2), max(0, x1) : max(0, x2)] = lower_bgr


def test_crossing_players_preserve_slot_identity_across_occlusion() -> None:
    cal = make_synthetic_rear_camera_cal()
    tracker = DoublesSlotTracker()
    frame_seq: list[FramePlayers] = []

    # Player A (white shorts, red shirt) starts left (X=1.8 -> 4.3), Player B (black shorts, blue shirt) starts right (X=4.3 -> 1.8)
    for fi in range(45):
        t = fi / 30.0
        alpha = min(1.0, max(0.0, (fi - 10) / 25.0))
        xa = 1.8 + alpha * 2.5
        xb = 4.3 - alpha * 2.5

        frame = np.full((1920, 1080, 3), (40, 130, 50), dtype=np.uint8)
        det_a = _make_person(cal, 0, xa, 2.5, conf=0.92)
        det_b = _make_person(cal, 1, xb, 3.6, conf=0.90)
        _paint_person(frame, det_a.bbox_xyxy, (40, 40, 220), (240, 240, 240))

        # Occlude Player B for 15 frames while passing behind Player A
        occluded_now = 17 <= fi <= 31
        raw = [det_a]
        if not occluded_now:
            _paint_person(frame, det_b.bbox_xyxy, (220, 60, 40), (25, 25, 25))
            raw.append(det_b)

        players = tracker.update(raw, frame, cal, t)
        frame_seq.append(FramePlayers(frame_idx=fi, timestamp_s=t, players=players))

    # After crossing & emerging, Player A (at X=4.3) must still be Near-1 and Player B (at X=1.8) still Near-2!
    last = {p.slot_label: p for p in frame_seq[-1].players}
    assert abs(last["Near-1"].court_xy[0] - 4.3) < 0.35
    assert abs(last["Near-2"].court_xy[0] - 1.8) < 0.35

    # Verify interpolation bridges the 15-frame occlusion smoothly
    bridged = interpolate_player_gaps(frame_seq, max_gap_frames=75)
    for fi in range(17, 32):
        n2 = next((p for p in bridged[fi].players if p.slot_label == "Near-2"), None)
        assert n2 is not None
        assert n2.is_occluded is True
        assert 1.7 <= n2.court_xy[0] <= 4.4


def test_occluded_torso_behind_foreground_player_projects_to_correct_side() -> None:
    cal = make_synthetic_rear_camera_cal()
    tracker = DoublesSlotTracker()

    # Foreground near player standing at (2.5, 2.2)
    fg = _make_person(cal, 0, 2.5, 2.2, conf=0.92)
    # Background near partner standing right behind at (2.55, 3.5), truncated at waist (y2 inside fg bbox!)
    bg_full = _make_person(cal, 1, 2.55, 3.5, conf=0.65)
    bx1, by1, bx2, _ = bg_full.bbox_xyxy
    fg_y1, fg_y2 = fg.bbox_xyxy[1], fg.bbox_xyxy[3]
    truncated_y2 = 0.5 * (fg_y1 + fg_y2)  # bottom edge ends inside fg torso
    bg_trunc = RawPersonDetection(
        track_id=1,
        bbox_xyxy=(bx1, by1, bx2, truncated_y2),
        confidence=0.65,
        keypoints_xyc=[],
    )

    kept = tracker.update([fg, bg_trunc], None, cal, 0.0)
    near_players = [p for p in kept if p.team == "near"]
    assert len(near_players) == 2
    for p in near_players:
        assert p.court_xy[1] < 6.0


def test_standing_still_hold_persists_beyond_max_occlusion_without_drift() -> None:
    cal = make_synthetic_rear_camera_cal()
    tracker = DoublesSlotTracker(max_occlusion_frames=30)

    p1 = _make_person(cal, 0, 1.8, 10.2, conf=0.92)
    p2 = _make_person(cal, 1, 4.4, 10.5, conf=0.92)
    init = tracker.update([p1, p2], None, cal, 0.0)
    f2_init = next(p for p in init if p.slot_label == "Far-2")

    # Drop Far-2 for 120 consecutive frames (> max_occlusion_frames=30):
    # slot must stay held standing still at exact last known court_xy and bbox_xyxy
    for fi in range(1, 121):
        res = tracker.update([p1], None, cal, fi / 30.0)
        f2 = next((p for p in res if p.slot_label == "Far-2"), None)
        assert f2 is not None
        assert f2.is_occluded is True
        assert f2.speed_mps == 0.0
        assert f2.court_xy == f2_init.court_xy
        assert f2.bbox_xyxy == f2_init.bbox_xyxy


def test_cross_net_occlusion_does_not_teleport_far_player_or_swap_slots() -> None:
    cal = make_synthetic_rear_camera_cal()
    tracker = DoublesSlotTracker()

    # Initialize 1 Near player and 2 Far players cleanly for 10 frames with distinct far uniforms
    for fi in range(10):
        frame = np.full((1920, 1080, 3), (40, 130, 50), dtype=np.uint8)
        n1 = _make_person(cal, 0, 2.2, 2.5, conf=0.92)
        f1 = _make_person(cal, 1, 2.4, 9.6, conf=0.90)
        f2 = _make_person(cal, 2, 4.2, 10.6, conf=0.90)
        _paint_person(frame, n1.bbox_xyxy, (25, 25, 25), (230, 230, 230))
        _paint_person(frame, f1.bbox_xyxy, (30, 30, 180), (25, 25, 25))
        _paint_person(frame, f2.bbox_xyxy, (230, 230, 230), (30, 30, 220))
        tracker.update([n1, f1, f2], frame, cal, fi / 30.0)

    # Now Near-1 crosses in front of Far-1 and truncates Far-1's lower legs behind Near-1
    frame = np.full((1920, 1080, 3), (40, 130, 50), dtype=np.uint8)
    n1_cross = _make_person(cal, 0, 2.45, 2.5, conf=0.92)
    f1_full = _make_person(cal, 1, 2.45, 9.6, conf=0.90)
    fx1, fy1, fx2, _ = f1_full.bbox_xyxy
    ny1, ny2 = n1_cross.bbox_xyxy[1], n1_cross.bbox_xyxy[3]
    f1_trunc = RawPersonDetection(
        track_id=1,
        bbox_xyxy=(fx1, fy1, fx2, max(fy1 + 20.0, 0.5 * (ny1 + ny2))),
        confidence=0.65,
        keypoints_xyc=[],
    )
    f2_same = _make_person(cal, 2, 3.8, 10.6, conf=0.90)
    _paint_person(frame, f1_trunc.bbox_xyxy, (30, 30, 180), (30, 30, 180))
    _paint_person(frame, f2_same.bbox_xyxy, (230, 230, 230), (30, 30, 220))
    _paint_person(frame, n1_cross.bbox_xyxy, (25, 25, 25), (230, 230, 230))

    res = tracker.update([n1_cross, f1_trunc, f2_same], frame, cal, 10 / 30.0)
    by_slot = {p.slot_label: p for p in res}
    assert "Far-1" in by_slot and "Far-2" in by_slot
    # Cross-net truncation must NOT teleport Far-1 >1m back or swap Far-1 and Far-2
    assert by_slot["Far-1"].court_xy[1] < 10.6
    assert by_slot["Far-1"].court_xy[0] < by_slot["Far-2"].court_xy[0]


def test_ankle_keypoint_toggling_does_not_cause_position_jumps() -> None:
    cal = make_synthetic_rear_camera_cal()
    tracker = DoublesSlotTracker()
    ys: list[float] = []

    for fi in range(12):
        det = _make_person(cal, 0, 3.0, 10.5, conf=0.90)
        # Toggle ankle keypoints: absent on even frames, shifted 14px upward on odd frames
        kps = list(det.keypoints_xyc)
        if fi % 2 == 0:
            kps[15] = (0.0, 0.0, 0.0)
            kps[16] = (0.0, 0.0, 0.0)
        else:
            kps[15] = (kps[15][0], kps[15][1] - 14.0, 0.9)
            kps[16] = (kps[16][0], kps[16][1] - 14.0, 0.9)
        toggled = RawPersonDetection(
            track_id=0,
            bbox_xyxy=det.bbox_xyxy,
            confidence=det.confidence,
            keypoints_xyc=kps,
        )
        res = tracker.update([toggled], None, cal, fi / 30.0)
        f1 = next(p for p in res if p.slot_label == "Far-1")
        ys.append(f1.court_xy[1])

    assert max(ys) - min(ys) < 0.05


def test_refine_player_tracks_repairs_segment_swap_and_smooths_jitter() -> None:
    cal = make_synthetic_rear_camera_cal()
    rng = np.random.default_rng(42)

    # Distinct synthetic color frames for Far-A and Far-B
    frame_seq: list[FramePlayers] = []
    hist_seq: list[dict[str, np.ndarray]] = []
    team_anchors: dict[str, np.ndarray] = {}

    for fi in range(40):
        t = fi / 30.0
        # Smooth ground-truth motion + synthetic jitter
        xa_gt = 2.0 + 0.02 * fi
        ya_gt = 10.2 + 0.01 * fi
        xb_gt = 4.2 - 0.01 * fi
        yb_gt = 10.6 - 0.01 * fi

        jitter_y = 0.65 if fi == 12 else float(rng.normal(0.0, 0.10))
        det_a = _make_person(cal, 3, xa_gt, ya_gt + jitter_y, conf=0.90)
        det_b = _make_person(cal, 4, xb_gt, yb_gt + float(rng.normal(0.0, 0.10)), conf=0.90)

        frame = np.full((1920, 1080, 3), (40, 130, 50), dtype=np.uint8)
        _paint_person(frame, det_a.bbox_xyxy, (25, 25, 200), (20, 20, 20))
        _paint_person(frame, det_b.bbox_xyxy, (235, 235, 235), (25, 25, 200))
        ha = extract_appearance_descriptor(frame, det_a.bbox_xyxy)
        hb = extract_appearance_descriptor(frame, det_b.bbox_xyxy)
        assert ha is not None and hb is not None

        if fi == 0:
            team_anchors["Far-1"] = ha
            team_anchors["Far-2"] = hb

        # Inject an artificial segment swap on frames 22..39
        swapped = fi >= 22
        label_a, id_a = ("Far-2", 4) if swapped else ("Far-1", 3)
        label_b, id_b = ("Far-1", 3) if swapped else ("Far-2", 4)

        from goodminton.core.types import PlayerDetection

        pa = PlayerDetection(
            track_id=id_a,
            team="far",
            slot_label=label_a,
            bbox_xyxy=det_a.bbox_xyxy,
            confidence=0.9,
            court_xy=(round(xa_gt, 3), round(ya_gt + jitter_y, 3)),
            is_occluded=False,
        )
        pb = PlayerDetection(
            track_id=id_b,
            team="far",
            slot_label=label_b,
            bbox_xyxy=det_b.bbox_xyxy,
            confidence=0.9,
            court_xy=(round(xb_gt, 3), round(yb_gt, 3)),
            is_occluded=False,
        )
        frame_seq.append(FramePlayers(frame_idx=fi, timestamp_s=t, players=[pa, pb]))
        hist_seq.append({label_a: ha, label_b: hb})

    refined = refine_player_tracks(
        frame_seq,
        calibration=cal,
        frame_hists=hist_seq,
        team_anchors=team_anchors,
        max_gap_frames=30,
    )

    # Check segment swap repaired on last frame: Far-1 stays near xa_gt (~2.78), Far-2 stays near xb_gt (~3.81)
    last = {p.slot_label: p for p in refined[-1].players}
    assert abs(last["Far-1"].court_xy[0] - (2.0 + 0.02 * 39)) < 0.25
    assert abs(last["Far-2"].court_xy[0] - (4.2 - 0.01 * 39)) < 0.25

    # Check Hampel + Savitzky-Golay suppressed the injected 0.65m spike at frame 12
    f1_y12 = next(p.court_xy[1] for p in refined[12].players if p.slot_label == "Far-1")
    assert abs(f1_y12 - (10.2 + 0.01 * 12)) < 0.25


def test_filter_far_roi_dets_drops_crop_edge_truncated_near_players() -> None:
    cal = make_synthetic_rear_camera_cal()
    far_roi = (89, 861, 1069, 1215)
    frame_h = cal.image_height  # 1920

    # Near player sliced at bottom edge of far_roi (y2 = 1212 inside fy1 = 1215)
    near_truncated = RawPersonDetection(
        track_id=100,
        bbox_xyxy=(490.0, 1005.0, 600.0, 1212.0),
        confidence=0.90,
        keypoints_xyc=[],
    )
    # Valid Far player at (3.2, 10.5) inside far_roi
    far_valid = _make_person(cal, 101, 3.2, 10.5, conf=0.88)

    kept = YoloPosePlayerDetector._filter_far_roi_dets(
        [near_truncated, far_valid], far_roi, frame_h, cal
    )
    assert len(kept) == 1
    assert kept[0].track_id == 101

