"""Tests for rally segmentation FSM and BWF Next-Server scoring logic."""

from __future__ import annotations

from goodminton.analytics.rally_fsm import segment_rallies
from goodminton.analytics.scoring import score_rallies
from goodminton.core.types import HitEvent, ShuttlePoint
from tests.test_calibration import make_synthetic_rear_camera_cal


def test_rally_fsm_and_next_server_crosscheck() -> None:
    cal = make_synthetic_rear_camera_cal()

    # Rally 0 (t=1.0..3.6): Near serves, Far hits last shot out of bounds -> Near wins
    # Rally 1 (t=7.5..10.0): Near serves (confirms Near won Rally 0), Near hits into net -> Far wins
    hits = [
        HitEvent(hit_idx=0, frame_idx=30, timestamp_s=1.0, hitter_side="near", hit_pos_3d=(2.5, 3.0, 1.1), audio_matched=True, confidence=0.9),
        HitEvent(hit_idx=1, frame_idx=60, timestamp_s=2.0, hitter_side="far", hit_pos_3d=(3.0, 10.0, 2.2), audio_matched=True, confidence=0.9),
        HitEvent(hit_idx=2, frame_idx=90, timestamp_s=3.0, hitter_side="near", hit_pos_3d=(4.0, 1.5, 1.8), audio_matched=True, confidence=0.9),
        HitEvent(hit_idx=3, frame_idx=114, timestamp_s=3.8, hitter_side="far", hit_pos_3d=(3.5, 11.5, 2.0), audio_matched=True, confidence=0.9),
        # Rally 1 starts at t=8.0
        HitEvent(hit_idx=4, frame_idx=240, timestamp_s=8.0, hitter_side="near", hit_pos_3d=(3.5, 3.5, 1.1), audio_matched=True, confidence=0.9),
        HitEvent(hit_idx=5, frame_idx=270, timestamp_s=9.0, hitter_side="far", hit_pos_3d=(2.0, 9.5, 2.1), audio_matched=True, confidence=0.9),
        HitEvent(hit_idx=6, frame_idx=294, timestamp_s=9.8, hitter_side="near", hit_pos_3d=(3.0, 5.2, 1.3), audio_matched=True, confidence=0.9),
    ]

    shuttle = [
        ShuttlePoint(frame_idx=h.frame_idx, timestamp_s=h.timestamp_s, x=540.0, y=1000.0, visible=True, confidence=0.9)
        for h in hits
    ]

    rallies = segment_rallies(shuttle, hits, [], cal, gap_end_s=2.2)
    assert len(rallies) == 2
    assert rallies[0].shot_count == 4
    assert rallies[1].shot_count == 3

    # Manually set landing_xy on last shot of each rally to simulate endpoints
    rallies[0].shots[-1].landing_xy = (3.2, -0.4)  # Far hit out past near baseline -> Near wins
    rallies[1].shots[-1].landing_xy = (3.0, 6.4)   # Near hit into net -> Far wins

    points = score_rallies(rallies)
    assert len(points) == 2
    assert points[0].winner_side == "near"
    assert points[0].near_score == 1 and points[0].far_score == 0
    assert not points[0].needs_review
    assert points[1].winner_side == "far"
    assert points[1].near_score == 1 and points[1].far_score == 1


def test_score_rallies_uses_singles_sideline_bounds() -> None:
    from goodminton.core.types import RallySegment, ShotMetrics

    rally = RallySegment(
        rally_idx=0,
        start_frame=0,
        end_frame=60,
        start_s=0.0,
        end_s=2.0,
        duration_s=2.0,
        shot_count=1,
        serving_side="near",
        shots=[
            ShotMetrics(
                shot_idx=0,
                rally_idx=0,
                start_frame=0,
                end_frame=60,
                start_s=0.0,
                end_s=2.0,
                hitter_side="near",
                landing_xy=(0.20, 10.0),  # Inside doubles (0..6.10), outside singles (0.46..5.64)
            )
        ],
    )
    pts_doubles = score_rallies([rally], match_type="doubles")
    pts_singles = score_rallies([rally], match_type="singles")
    assert pts_doubles[0].outcome == "in_bounds"
    assert pts_doubles[0].winner_side == "near"
    assert pts_singles[0].outcome == "out_of_bounds"
    assert pts_singles[0].winner_side == "far"
