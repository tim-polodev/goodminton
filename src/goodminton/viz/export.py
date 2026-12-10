"""JSON and CSV exporters for Goodminton match analysis results."""

from __future__ import annotations

import csv
from pathlib import Path

from goodminton.core.types import MatchAnalysis


def export_match_analysis(analysis: MatchAnalysis, output_dir: str | Path) -> dict[str, Path]:
    """Export match_analysis.json, rallies.csv, and shots.csv to `output_dir`."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "match_analysis.json"
    json_path.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")

    points_by_rally = {p.rally_idx: p for p in analysis.points}
    rallies_csv = out_dir / "rallies.csv"
    with rallies_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "rally_idx",
                "start_s",
                "end_s",
                "duration_s",
                "shot_count",
                "serving_side",
                "winner_side",
                "outcome",
                "near_score",
                "far_score",
                "max_speed_kmh",
                "avg_speed_kmh",
                "needs_review",
                "reason",
            ]
        )
        for r in analysis.rallies:
            pt = points_by_rally.get(r.rally_idx)
            writer.writerow(
                [
                    r.rally_idx,
                    r.start_s,
                    r.end_s,
                    r.duration_s,
                    r.shot_count,
                    r.serving_side or "",
                    pt.winner_side if pt else "",
                    pt.outcome if pt else "",
                    pt.near_score if pt else "",
                    pt.far_score if pt else "",
                    r.max_speed_kmh if r.max_speed_kmh is not None else "",
                    r.avg_speed_kmh if r.avg_speed_kmh is not None else "",
                    pt.needs_review if pt else "",
                    pt.reason if pt else "",
                ]
            )

    shots_csv = out_dir / "shots.csv"
    with shots_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "shot_idx",
                "rally_idx",
                "start_s",
                "end_s",
                "hitter_side",
                "hitter_slot",
                "launch_speed_kmh",
                "avg_speed_kmh",
                "max_height_m",
                "landing_x",
                "landing_y",
                "reproj_error_px",
                "method",
                "confidence",
            ]
        )
        for r in analysis.rallies:
            for s in r.shots:
                writer.writerow(
                    [
                        s.shot_idx,
                        s.rally_idx,
                        s.start_s,
                        s.end_s,
                        s.hitter_side or "",
                        s.hitter_slot or "",
                        s.launch_speed_kmh if s.launch_speed_kmh is not None else "",
                        s.avg_speed_kmh if s.avg_speed_kmh is not None else "",
                        s.max_height_m if s.max_height_m is not None else "",
                        s.landing_xy[0] if s.landing_xy else "",
                        s.landing_xy[1] if s.landing_xy else "",
                        s.reproj_error_px if s.reproj_error_px is not None else "",
                        s.method,
                        s.confidence,
                    ]
                )

    out: dict[str, Path] = {"json": json_path, "rallies_csv": rallies_csv, "shots_csv": shots_csv}
    if analysis.playtime_segments:
        playtime_csv = out_dir / "playtime.csv"
        with playtime_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "segment_idx",
                    "start_s",
                    "end_s",
                    "duration_s",
                    "start_frame",
                    "end_frame",
                    "audio_hit_count",
                    "peak_player_speed_mps",
                    "shuttle_visible_ratio",
                    "confidence",
                ]
            )
            for seg in analysis.playtime_segments:
                writer.writerow(
                    [
                        seg.segment_idx,
                        seg.start_s,
                        seg.end_s,
                        seg.duration_s,
                        seg.start_frame,
                        seg.end_frame,
                        seg.audio_hit_count,
                        seg.peak_player_speed_mps,
                        seg.shuttle_visible_ratio,
                        seg.confidence,
                    ]
                )
        out["playtime_csv"] = playtime_csv

    return out
