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
    smooth_player_trajectories,
    verify_and_fix_team_swaps,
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


def test_unoccluded_overlap_and_bending_do_not_trigger_false_depth_yanks() -> None:
    cal = make_synthetic_rear_camera_cal()
    tracker = DoublesSlotTracker()

    # Initialize Far-1 (front at Y=8.7), Far-2 (back at Y=11.8), Near-1 (front at Y=2.5)
    for fi in range(6):
        n1 = _make_person(cal, 0, 2.2, 2.5, conf=0.92)
        f1 = _make_person(cal, 1, 3.05, 8.7, conf=0.90)
        f2 = _make_person(cal, 2, 3.05, 11.8, conf=0.90)
        tracker.update([n1, f1, f2], None, cal, fi / 30.0)

    # Case A: Near-1 walks right in front of unoccluded Far-2 (feet still on ground at Y=11.8)
    n1_front = _make_person(cal, 0, 3.05, 2.5, conf=0.92)
    f1_side = _make_person(cal, 1, 4.3, 8.7, conf=0.90)
    f2_unocc = _make_person(cal, 2, 3.05, 11.8, conf=0.90)
    res_a = tracker.update([n1_front, f1_side, f2_unocc], None, cal, 6 / 30.0)
    f2_a = next(p for p in res_a if p.slot_label == "Far-2")
    assert abs(f2_a.court_xy[1] - 11.8) < 0.15

    # Case B: Unoccluded Far-2 stands 3m behind closer Far-1 with identical X (y2 stays on floor)
    n1_away = _make_person(cal, 0, 1.5, 2.5, conf=0.92)
    f1_front = _make_person(cal, 1, 3.05, 8.7, conf=0.90)
    res_b = tracker.update([n1_away, f1_front, f2_unocc], None, cal, 7 / 30.0)
    f2_b = next(p for p in res_b if p.slot_label == "Far-2")
    assert abs(f2_b.court_xy[1] - 11.8) < 0.15

    # Case C: Far-2 bends down (top y1 drops to Z=1.05m while feet y2 stay at Y=11.8) behind Near-1
    head_bent = project_3d_to_pixel(cal, np.array([[3.05, 11.8, 1.05]]))[0]
    bx1, _, bx2, by2 = f2_unocc.bbox_xyxy
    f2_bent = RawPersonDetection(
        track_id=2,
        bbox_xyxy=(bx1, float(head_bent[1]), bx2, by2),
        confidence=0.85,
        keypoints_xyc=[],
    )
    res_c = tracker.update([n1_front, f1_side, f2_bent], None, cal, 8 / 30.0)
    f2_c = next(p for p in res_c if p.slot_label == "Far-2")
    assert abs(f2_c.court_xy[1] - 11.8) < 0.15


def test_kinematic_smoother_flattens_far_yoyo_and_preserves_near_sprint() -> None:
    from goodminton.core.types import PlayerDetection

    cal = make_synthetic_rear_camera_cal()
    frame_seq: list[FramePlayers] = []
    depth_unrel: list[set[str]] = []

    n_frames = 90
    near_gt_ys: list[float] = []
    for fi in range(n_frames):
        t = fi / 30.0
        # Far-1 stationary around (3.2, 11.0), except 15-frame 3m upward leg-occlusion yoyo
        fy_true = 11.0
        f_unrel = False
        if 35 <= fi <= 49:
            fy_meas = fy_true + 3.0 * float(np.sin(np.pi * (fi - 34) / 16.0))
            det_f = _make_person(cal, 3, 3.2, fy_meas, conf=0.45)
            # Simulate upward leg-occlusion cut on bbox height
            bx1, by1, bx2, by2 = det_f.bbox_xyxy
            det_f = RawPersonDetection(
                track_id=3,
                bbox_xyxy=(bx1, by1, bx2, by1 + 0.65 * (by2 - by1)),
                confidence=0.45,
                keypoints_xyc=[],
            )
            f_unrel = True
        else:
            fy_meas = fy_true
            det_f = _make_person(cal, 3, 3.2, fy_meas, conf=0.90)

        # Near-1 genuine sprint from Y=3.0m (fi<=25) to Y=5.5m (fi>=55)
        if fi <= 25:
            ny_true = 3.0
        elif fi >= 55:
            ny_true = 5.5
        else:
            s = (fi - 25) / 30.0
            # Smoothstep ease-in-out
            ny_true = 3.0 + 2.5 * (3 * s * s - 2 * s * s * s)
        near_gt_ys.append(ny_true)
        det_n = _make_person(cal, 1, 2.2, ny_true, conf=0.92)

        pf = PlayerDetection(
            track_id=3,
            team="far",
            slot_label="Far-1",
            bbox_xyxy=det_f.bbox_xyxy,
            confidence=det_f.confidence,
            court_xy=(3.2, round(fy_meas, 3)),
            is_occluded=False,
        )
        pn = PlayerDetection(
            track_id=1,
            team="near",
            slot_label="Near-1",
            bbox_xyxy=det_n.bbox_xyxy,
            confidence=det_n.confidence,
            court_xy=(2.2, round(ny_true, 3)),
            is_occluded=False,
        )
        frame_seq.append(FramePlayers(frame_idx=fi, timestamp_s=t, players=[pn, pf]))
        depth_unrel.append({"Far-1"} if f_unrel else set())

    smoothed = smooth_player_trajectories(
        frame_seq,
        calibration=cal,
        frame_depth_unreliable=depth_unrel,
        max_speed_mps=6.0,
        kinematic_sigma_px=3.5,
        kinematic_sigma_acc=6.5,
    )

    f_ys = np.array([next(p for p in fp.players if p.slot_label == "Far-1").court_xy[1] for fp in smoothed])
    f_xs = np.array([next(p for p in fp.players if p.slot_label == "Far-1").court_xy[0] for fp in smoothed])
    n_ys = np.array([next(p for p in fp.players if p.slot_label == "Near-1").court_xy[1] for fp in smoothed])
    n_xs = np.array([next(p for p in fp.players if p.slot_label == "Near-1").court_xy[0] for fp in smoothed])

    dt = 1.0 / 30.0
    f_spd = np.hypot(np.diff(f_xs), np.diff(f_ys)) / dt
    n_spd = np.hypot(np.diff(n_xs), np.diff(n_ys)) / dt

    assert float(np.max(f_spd)) <= 6.2
    assert float(np.max(n_spd)) <= 6.2
    # 3m Far-court leg-occlusion yo-yo must be flattened to < 0.6m from true Y=11.0
    assert float(np.max(np.abs(f_ys[35:50] - 11.0))) < 0.60
    # Genuine Near-court sprint must be preserved within < 0.35m
    assert float(np.max(np.abs(n_ys - np.array(near_gt_ys)))) < 0.35


def test_viterbi_repairs_brief_front_back_swap_with_vertical_pixel_separation() -> None:
    from goodminton.core.types import PlayerDetection

    cal = make_synthetic_rear_camera_cal()
    frame_seq: list[FramePlayers] = []
    hist_seq: list[dict[str, np.ndarray]] = []
    team_anchors: dict[str, np.ndarray] = {}

    for fi in range(30):
        t = fi / 30.0
        # Real A at front (2.4, 8.7), Real B at (3.2, 11.6) visually (y2 sep >= 22px, iou == 0),
        # while reported court_xy for B sits at (3.1, 9.2) so court_dist = 0.86m (< 0.9m!).
        det_a = _make_person(cal, 3, 2.4, 8.7, conf=0.90)
        det_b_img = _make_person(cal, 4, 3.2, 11.6, conf=0.90)
        assert abs(det_a.bbox_xyxy[3] - det_b_img.bbox_xyxy[3]) >= 22.0

        frame = np.full((1920, 1080, 3), (40, 130, 50), dtype=np.uint8)
        _paint_person(frame, det_a.bbox_xyxy, (25, 25, 200), (20, 20, 20))
        _paint_person(frame, det_b_img.bbox_xyxy, (235, 235, 235), (25, 25, 200))
        ha = extract_appearance_descriptor(frame, det_a.bbox_xyxy)
        hb = extract_appearance_descriptor(frame, det_b_img.bbox_xyxy)
        assert ha is not None and hb is not None
        if fi == 0:
            team_anchors["Far-1"] = ha
            team_anchors["Far-2"] = hb

        # Occluded crossing frame at fi=11 followed by swapped labels on fi=12..29
        swapped = fi >= 12
        label_a, id_a = ("Far-2", 4) if swapped else ("Far-1", 3)
        label_b, id_b = ("Far-1", 3) if swapped else ("Far-2", 4)

        pa = PlayerDetection(
            track_id=id_a,
            team="far",
            slot_label=label_a,
            bbox_xyxy=det_a.bbox_xyxy,
            confidence=0.9,
            court_xy=(2.4, 8.7),
            is_occluded=(fi == 11),
        )
        pb = PlayerDetection(
            track_id=id_b,
            team="far",
            slot_label=label_b,
            bbox_xyxy=det_b_img.bbox_xyxy,
            confidence=0.9,
            court_xy=(3.1, 9.2),
            is_occluded=(fi == 11),
        )
        frame_seq.append(FramePlayers(frame_idx=fi, timestamp_s=t, players=[pa, pb]))
        hist_seq.append({label_a: ha, label_b: hb})

    fixed = verify_and_fix_team_swaps(
        frame_seq, frame_hists=hist_seq, team_anchors=team_anchors, max_gap_frames=30
    )
    for fi in range(12, 30):
        by_slot = {p.slot_label: p for p in fixed[fi].players}
        assert abs(by_slot["Far-1"].court_xy[1] - 8.7) < 0.05
        assert abs(by_slot["Far-2"].court_xy[1] - 9.2) < 0.05


def test_gradual_leg_occlusion_behind_teammate_does_not_drift_outside_court() -> None:
    from goodminton.core.types import FramePlayers

    cal = make_synthetic_rear_camera_cal()
    tracker = DoublesSlotTracker(max_occlusion_frames=140)

    # Phase 1: Clean separation for 10 frames (Far-1 at (3.6, 8.7), Far-2 at (4.1, 10.8))
    frame_seq: list[FramePlayers] = []
    depth_unrel: list[set[str]] = []
    far2_base = _make_person(cal, 2, 3.2, 10.8, conf=0.88)
    bx1, by1, bx2, by2_full = far2_base.bbox_xyxy
    bh_full = by2_full - by1

    for fi in range(10):
        t = fi / 30.0
        f1 = _make_person(cal, 1, 3.6, 8.7, conf=0.90)
        f2 = _make_person(cal, 2, 4.1 - 0.09 * fi, 10.8, conf=0.88)
        pl = tracker.update([f1, f2], None, cal, t)
        frame_seq.append(FramePlayers(frame_idx=fi, timestamp_s=t, players=pl))
        depth_unrel.append(tracker.get_frame_depth_unreliable()[-1])

    # Phase 2: Far-1 steps in front at X=3.2 and gradually eats Far-2's legs 3.5px/frame down to 42px head-only box
    for k in range(20):
        fi = 10 + k
        t = fi / 30.0
        f1 = _make_person(cal, 1, 3.2, 8.7 + 0.08 * k, conf=0.90)
        y2_cut = max(by1 + 42.0, by2_full - 3.5 * (k + 1))
        f2_cut = RawPersonDetection(
            track_id=2,
            bbox_xyxy=(bx1, by1, bx2, y2_cut),
            confidence=0.60 if y2_cut > by1 + 55.0 else 0.35,
            keypoints_xyc=[],
        )
        pl = tracker.update([f1, f2_cut], None, cal, t)
        frame_seq.append(FramePlayers(frame_idx=fi, timestamp_s=t, players=pl))
        depth_unrel.append(tracker.get_frame_depth_unreliable()[-1])

    # Phase 3: 110-frame full occlusion hold (only Far-1 detected)
    for k in range(110):
        fi = 30 + k
        t = fi / 30.0
        f1 = _make_person(cal, 1, 3.2, 10.3, conf=0.90)
        pl = tracker.update([f1], None, cal, t)
        frame_seq.append(FramePlayers(frame_idx=fi, timestamp_s=t, players=pl))
        depth_unrel.append(tracker.get_frame_depth_unreliable()[-1])

    # Phase 4: Re-emergence at (2.8, 11.3) cleanly unoccluded for 10 frames
    for k in range(10):
        fi = 140 + k
        t = fi / 30.0
        f1 = _make_person(cal, 1, 3.4, 9.5, conf=0.90)
        f2 = _make_person(cal, 2, 2.8, 11.3, conf=0.88)
        pl = tracker.update([f1, f2], None, cal, t)
        frame_seq.append(FramePlayers(frame_idx=fi, timestamp_s=t, players=pl))
        depth_unrel.append(tracker.get_frame_depth_unreliable()[-1])

    refined = refine_player_tracks(
        frame_seq,
        calibration=cal,
        max_gap_frames=140,
        frame_depth_unreliable=depth_unrel,
    )
    f2_ys = [next(p for p in fp.players if p.slot_label == "Far-2").court_xy[1] for fp in refined]
    assert bh_full > 60.0
    assert min(f2_ys) >= 10.2
    assert max(f2_ys) <= 12.2


def test_minimap_renders_custom_player_names() -> None:
    from goodminton.core.types import PlayerDetection
    from goodminton.viz.renderer import _display_name, _draw_minimap

    names = {"Near-1": "Alice", "Near-2": "Bob", "Far-1": "Carol", "Far-2": "Dave"}
    assert _display_name("Near-1", names) == "Alice"
    assert _display_name("Far-2", names) == "Dave"
    assert _display_name("Near-1", None) == "Near-1"

    frame = np.zeros((1920, 1080, 3), dtype=np.uint8)
    players = [
        PlayerDetection(track_id=1, team="near", slot_label="Near-1", bbox_xyxy=(300, 1100, 400, 1300), confidence=0.9, court_xy=(2.0, 3.2)),
        PlayerDetection(track_id=2, team="near", slot_label="Near-2", bbox_xyxy=(600, 1100, 700, 1300), confidence=0.9, court_xy=(4.2, 3.4)),
        PlayerDetection(track_id=3, team="far", slot_label="Far-1", bbox_xyxy=(500, 960, 560, 1100), confidence=0.9, court_xy=(3.1, 8.7)),
        PlayerDetection(track_id=4, team="far", slot_label="Far-2", bbox_xyxy=(510, 960, 555, 1060), confidence=0.5, court_xy=(3.1, 11.2), is_occluded=True),
    ]
    before = frame.copy()
    _draw_minimap(frame, players, active_shot=None, player_names=names, top_y=24)
    assert not np.array_equal(frame, before)


def test_compute_roi_handles_behind_camera_near_points() -> None:
    import cv2
    from goodminton.core.types import CalibrationData

    w, h = 1920, 1080
    K = np.array([[1050.0, 0.0, w * 0.5], [0.0, 1050.0, h * 0.5], [0.0, 0.0, 1.0]])
    dist = np.zeros(5)
    # Close-mounted 16:9 camera at (3.05, -0.5, 2.5): y=-1.2 lies behind the camera plane
    cam_pos = np.array([3.05, -0.5, 2.5])
    target = np.array([3.05, 8.0, 0.2])
    forward = target - cam_pos
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    cam_down = np.cross(forward, right)
    R = np.vstack([right, cam_down, forward])
    rvec, _ = cv2.Rodrigues(R)
    tvec = -R @ cam_pos
    cal = CalibrationData(
        image_width=w,
        image_height=h,
        camera_matrix=K.tolist(),
        dist_coeffs=dist.tolist(),
        rvec=rvec.reshape(3).tolist(),
        tvec=tvec.reshape(3).tolist(),
    )

    det = YoloPosePlayerDetector(enable_pose=False)
    court_roi, far_roi = det._get_rois(cal, w, h)
    assert court_roi[0] == 0
    assert court_roi[2] == w
    assert court_roi[3] == h
    assert far_roi[2] > far_roi[0]


def test_off_court_bystander_does_not_hijack_occluded_slot() -> None:
    cal = make_synthetic_rear_camera_cal()
    tracker = DoublesSlotTracker()

    # Initialize Far-1 (2.4, 10.8) and Far-2 (3.8, 8.8) inside court with distinct uniforms
    for fi in range(6):
        frame = np.full((1920, 1080, 3), (40, 130, 50), dtype=np.uint8)
        f1 = _make_person(cal, 0, 2.4, 10.8, conf=0.90)
        f2 = _make_person(cal, 1, 3.8, 8.8, conf=0.90)
        bystander = _make_person(cal, 2, 6.85, 9.5, conf=0.85)
        _paint_person(frame, f1.bbox_xyxy, (30, 30, 210), (20, 20, 20))
        _paint_person(frame, f2.bbox_xyxy, (235, 235, 235), (25, 25, 200))
        _paint_person(frame, bystander.bbox_xyxy, (30, 30, 210), (20, 20, 20))
        tracker.update([f1, f2, bystander], frame, cal, fi / 30.0)

    # Occlude Far-1 for 3 frames while bystander (matching Far-1 colors) stands at x=6.85
    for fi in range(6, 9):
        frame = np.full((1920, 1080, 3), (40, 130, 50), dtype=np.uint8)
        f2 = _make_person(cal, 1, 3.8, 8.8, conf=0.90)
        bystander = _make_person(cal, 2, 6.85, 9.5, conf=0.85)
        _paint_person(frame, f2.bbox_xyxy, (235, 235, 235), (25, 25, 200))
        _paint_person(frame, bystander.bbox_xyxy, (30, 30, 210), (20, 20, 20))
        res = tracker.update([f2, bystander], frame, cal, fi / 30.0)
        f1_out = next(p for p in res if p.slot_label == "Far-1")
        assert f1_out.is_occluded is True
        assert f1_out.court_xy[0] < 6.1

    # Far-1 re-emerges inside court at (2.6, 10.6): slot re-locks onto real player
    frame = np.full((1920, 1080, 3), (40, 130, 50), dtype=np.uint8)
    f1_back = _make_person(cal, 0, 2.6, 10.6, conf=0.90)
    f2 = _make_person(cal, 1, 3.8, 8.8, conf=0.90)
    bystander = _make_person(cal, 2, 6.85, 9.5, conf=0.85)
    _paint_person(frame, f1_back.bbox_xyxy, (30, 30, 210), (20, 20, 20))
    _paint_person(frame, f2.bbox_xyxy, (235, 235, 235), (25, 25, 200))
    _paint_person(frame, bystander.bbox_xyxy, (30, 30, 210), (20, 20, 20))
    res = tracker.update([f1_back, f2, bystander], frame, cal, 9 / 30.0)
    f1_out = next(p for p in res if p.slot_label == "Far-1")
    assert f1_out.is_occluded is False
    assert abs(f1_out.court_xy[0] - 2.6) < 0.30


def test_slot_recovers_from_off_court_hold_onto_in_court_player() -> None:
    cal = make_synthetic_rear_camera_cal()
    tracker = DoublesSlotTracker()

    # Walk Far-1 from inside court out past left sideline (x=-0.80) while Far-2 stays at (2.2, 10.5)
    for fi, x_pos in enumerate([0.4, -0.1, -0.5, -0.8]):
        frame = np.full((1920, 1080, 3), (40, 130, 50), dtype=np.uint8)
        f1 = _make_person(cal, 0, x_pos, 9.5, conf=0.90)
        f2 = _make_person(cal, 1, 2.2, 10.5, conf=0.90)
        _paint_person(frame, f1.bbox_xyxy, (30, 30, 210), (20, 20, 20))
        _paint_person(frame, f2.bbox_xyxy, (235, 235, 235), (25, 25, 200))
        tracker.update([f1, f2], frame, cal, fi / 30.0)

    # Hold Far-1 off-court for 6 frames while real player is missing
    for fi in range(4, 10):
        frame = np.full((1920, 1080, 3), (40, 130, 50), dtype=np.uint8)
        f2 = _make_person(cal, 1, 2.2, 10.5, conf=0.90)
        _paint_person(frame, f2.bbox_xyxy, (235, 235, 235), (25, 25, 200))
        res = tracker.update([f2], frame, cal, fi / 30.0)
        f1_out = next(p for p in res if p.slot_label == "Far-1")
        assert f1_out.is_occluded is True
        assert f1_out.court_xy[0] < -0.5

    # Real Far-1 returns cleanly inside the court > 5m away at (4.5, 10.5)
    frame = np.full((1920, 1080, 3), (40, 130, 50), dtype=np.uint8)
    f1_in = _make_person(cal, 0, 4.5, 10.5, conf=0.92)
    f2 = _make_person(cal, 1, 2.2, 10.5, conf=0.90)
    _paint_person(frame, f1_in.bbox_xyxy, (30, 30, 210), (20, 20, 20))
    _paint_person(frame, f2.bbox_xyxy, (235, 235, 235), (25, 25, 200))
    res = tracker.update([f1_in, f2], frame, cal, 10 / 30.0)
    f1_out = next(p for p in res if p.slot_label == "Far-1")
    assert f1_out.is_occluded is False
    assert abs(f1_out.court_xy[0] - 4.5) < 0.35


def test_slot_initialization_prefers_on_court_over_off_court_spectator() -> None:
    cal = make_synthetic_rear_camera_cal()
    tracker = DoublesSlotTracker()

    spec = _make_person(cal, 0, -0.70, 9.0, conf=0.95)
    f1 = _make_person(cal, 1, 2.0, 10.0, conf=0.88)
    f2 = _make_person(cal, 2, 4.5, 10.5, conf=0.88)
    res = tracker.update([spec, f1, f2], None, cal, 0.0)
    far_xs = sorted(p.court_xy[0] for p in res if p.team == "far")
    assert len(far_xs) == 2
    assert abs(far_xs[0] - 2.0) < 0.25
    assert abs(far_xs[1] - 4.5) < 0.25


def test_detect_match_type_singles_with_bystanders_vs_doubles() -> None:
    from goodminton.players.slot_tracker import detect_match_type

    cal = make_synthetic_rear_camera_cal()
    # 1. Clean 1v1 with off-court bystanders outside strict court bounds (x = -0.75 and x = 6.75)
    singles_batches = [
        [
            _make_person(cal, 0, 2.8, 2.5, conf=0.90),
            _make_person(cal, 1, 3.2, 10.5, conf=0.88),
            _make_person(cal, 2, -0.75, 4.0, conf=0.92),
            _make_person(cal, 3, 6.75, 9.0, conf=0.92),
        ]
        for _ in range(10)
    ]
    mt_1v1, diag_1v1 = detect_match_type(singles_batches, cal)
    assert mt_1v1 == "singles"
    assert diag_1v1["median_total"] == 2.0
    assert diag_1v1["frac_ge3"] == 0.0

    # 2. Doubles 2v2 with partial occlusion (3 players visible on some frames)
    doubles_batches = []
    for i in range(10):
        dets = [
            _make_person(cal, 0, 1.5, 2.5, conf=0.90),
            _make_person(cal, 1, 4.5, 3.0, conf=0.90),
            _make_person(cal, 2, 1.8, 10.5, conf=0.85),
        ]
        if i % 3 != 0:
            dets.append(_make_person(cal, 3, 4.4, 10.8, conf=0.85))
        doubles_batches.append(dets)
    mt_2v2, diag_2v2 = detect_match_type(doubles_batches, cal)
    assert mt_2v2 == "doubles"
    assert diag_2v2["frac_ge3"] == 1.0

    # 3. Empty frames fall back safely to doubles
    mt_empty, diag_empty = detect_match_type([[], []], cal)
    assert mt_empty == "doubles"
    assert diag_empty["active_frames"] == 0.0


def test_singles_tracker_max_per_side_1_ignores_runoff_bystander() -> None:
    cal = make_synthetic_rear_camera_cal()
    tracker = DoublesSlotTracker(max_per_side=1)

    near_player = _make_person(cal, 0, 2.4, 2.5, conf=0.92)
    far_player = _make_person(cal, 1, 3.8, 10.5, conf=0.90)
    bystander_near = _make_person(cal, 2, -0.75, 3.0, conf=0.95)
    bystander_far = _make_person(cal, 3, 6.80, 10.0, conf=0.95)

    res = tracker.update([near_player, far_player, bystander_near, bystander_far], None, cal, 0.0)
    labels = {p.slot_label for p in res}
    assert labels == {"Near-1", "Far-1"}
    near_p = next(p for p in res if p.slot_label == "Near-1")
    far_p = next(p for p in res if p.slot_label == "Far-1")
    assert abs(near_p.court_xy[0] - 2.4) < 0.25
    assert abs(far_p.court_xy[0] - 3.8) < 0.25




