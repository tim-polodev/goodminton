"""BWF rally-point attribution and Next-Server cross-check scoring engine."""

from __future__ import annotations

from pathlib import Path

from goodminton.calibration.court_model import NET_Y_M, is_in_doubles_bounds, is_in_singles_bounds
from goodminton.core.interfaces import ScoreRefinerBackend
from goodminton.core.types import (
    FramePlayers,
    MatchType,
    PointEvent,
    RallyOutcome,
    RallySegment,
    TeamSide,
)


class NoOpScoreRefiner:
    """Default local score refiner (no external VLM/cloud calls)."""

    def refine_points(
        self,
        video_path: str | Path,
        rallies: list[RallySegment],
        points: list[PointEvent],
        frame_players: list[FramePlayers],
    ) -> list[PointEvent]:
        return points


def _opponent(side: TeamSide | None) -> TeamSide | None:
    if side == "near":
        return "far"
    if side == "far":
        return "near"
    return None


def _classify_visual_outcome(
    rally: RallySegment,
    match_type: MatchType = "doubles",
) -> tuple[RallyOutcome, TeamSide | None, tuple[float, float] | None, float]:
    if not rally.shots:
        return "unknown", None, None, 0.1
    last_shot = rally.shots[-1]
    hitter = last_shot.hitter_side
    landing = last_shot.landing_xy
    if hitter is None or landing is None:
        return "unknown", None, landing, 0.2

    lx, ly = landing
    # Net fault: shuttle stops near net on the hitter's own side
    on_hitter_side_near_net = (
        (hitter == "near" and (NET_Y_M - 1.1) <= ly <= (NET_Y_M + 0.15))
        or (hitter == "far" and (NET_Y_M - 0.15) <= ly <= (NET_Y_M + 1.1))
    )
    if on_hitter_side_near_net:
        return "net_fault", _opponent(hitter), landing, 0.72

    # Check if shuttle crossed to opponent's court side
    crossed_net = (hitter == "near" and ly > NET_Y_M) or (hitter == "far" and ly < NET_Y_M)
    if not crossed_net:
        # Dropped on hitter's own side
        return "net_fault", _opponent(hitter), landing, 0.68

    in_bounds = (
        is_in_singles_bounds(lx, ly, margin_m=0.08)
        if match_type == "singles"
        else is_in_doubles_bounds(lx, ly, margin_m=0.08)
    )
    if in_bounds:
        return "in_bounds", hitter, landing, 0.65
    return "out_of_bounds", _opponent(hitter), landing, 0.60


def score_rallies(
    rallies: list[RallySegment],
    video_path: str | Path = "",
    frame_players: list[FramePlayers] | None = None,
    refiner: ScoreRefinerBackend | None = None,
    match_type: MatchType = "doubles",
) -> list[PointEvent]:
    """Attribute each rally point using physical outcome + BWF Next-Server cross-check."""
    points: list[PointEvent] = []
    near_score = 0
    far_score = 0

    for i, rally in enumerate(rallies):
        outcome, visual_winner, landing_xy, vis_conf = _classify_visual_outcome(
            rally, match_type=match_type
        )
        last_hitter = rally.shots[-1].hitter_side if rally.shots else None
        next_server = rallies[i + 1].serving_side if (i + 1) < len(rallies) else None

        winner: TeamSide | None = visual_winner
        conf = vis_conf
        needs_review = False
        reason = f"visual:{outcome}"

        if next_server is not None:
            if visual_winner == next_server:
                winner = visual_winner
                conf = min(0.96, vis_conf + 0.25)
                reason = f"visual:{outcome}+next_server_confirmed"
            elif visual_winner is None:
                winner = next_server
                conf = 0.72
                reason = "inferred_from_next_server"
            else:
                # Disagreement between visual landing & BWF rule (winner serves next)
                winner = next_server
                conf = 0.55
                needs_review = True
                reason = f"conflict(visual={visual_winner}:{outcome}, next_server={next_server})"
        else:
            # Final rally in clip has no Rally N+1
            if visual_winner is None or vis_conf < 0.65:
                needs_review = True
                reason = f"final_rally:{outcome}_low_conf"

        if winner == "near":
            near_score += 1
        elif winner == "far":
            far_score += 1

        points.append(
            PointEvent(
                rally_idx=rally.rally_idx,
                winner_side=winner,
                serving_side=rally.serving_side,
                next_serving_side=next_server,
                outcome=outcome,
                last_hitter_side=last_hitter,
                landing_xy=landing_xy,
                near_score=near_score,
                far_score=far_score,
                confidence=round(conf, 3),
                needs_review=needs_review,
                reason=reason,
            )
        )

    if refiner is not None:
        points = refiner.refine_points(video_path, rallies, points, frame_players or [])
    return points
