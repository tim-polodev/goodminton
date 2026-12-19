"""End-to-end Goodminton match analysis orchestrator."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from goodminton.analytics.playtime import detect_playtime
from goodminton.analytics.rally_fsm import segment_rallies
from goodminton.analytics.scoring import NoOpScoreRefiner, score_rallies
from goodminton.calibration.auto_detect import auto_detect_court
from goodminton.core.config import PipelineConfig, resolve_torch_device
from goodminton.core.interfaces import PlayerDetectorBackend, ScoreRefinerBackend, ShuttleTrackerBackend
from goodminton.core.types import CalibrationData, FramePlayers, MatchAnalysis, MatchType
from goodminton.physics.hits import detect_hits
from goodminton.physics.shuttle_3d import reconstruct_shuttle_3d_track
from goodminton.players.detector import YoloPosePlayerDetector
from goodminton.players.slot_tracker import detect_match_type, refine_player_tracks
from goodminton.shuttle.postprocess import clean_shuttle_track
from goodminton.shuttle.tracker import MotionBlobShuttleTracker, TrackNetV3OnnxTracker
from goodminton.video.audio import detect_audio_hits, extract_audio_pcm
from goodminton.video.reader import VideoReader, probe_video, resolve_effective_fps, sample_video_frames
from goodminton.viz.export import export_match_analysis
from goodminton.viz.heatmap import render_player_heatmap
from goodminton.viz.renderer import render_annotated_video


def _fmt_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    mins, s = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m{s:02d}s"
    hrs, m = divmod(mins, 60)
    return f"{hrs}h{m:02d}m{s:02d}s"


def _log(msg: str, verbose: bool) -> None:
    if verbose:
        print(msg, flush=True)


def run_analysis(
    video_path: str | Path,
    calibration_path: str | Path | None = None,
    output_dir: str | Path = "outputs",
    config: PipelineConfig | None = None,
    start_s: float = 0.0,
    duration_s: float | None = None,
    render_video: bool = False,
    player_detector: PlayerDetectorBackend | None = None,
    shuttle_tracker: ShuttleTrackerBackend | None = None,
    score_refiner: ScoreRefinerBackend | None = None,
    verbose: bool = True,
) -> MatchAnalysis:
    """Run the full badminton video analysis pipeline and export results."""
    cfg = config or PipelineConfig()
    vpath = Path(video_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_t0 = time.perf_counter()

    meta = probe_video(vpath)
    fps = meta.fps if meta.fps > 0 else 30.0
    eff_fps, use_sample_fps = resolve_effective_fps(fps, cfg.sample_fps)
    if duration_s is not None:
        total_frames = max(1, int(round(duration_s * eff_fps)))
    elif start_s > 0.0:
        total_frames = max(1, int(round(max(0.0, meta.duration_s - start_s) * eff_fps)))
    elif use_sample_fps:
        total_frames = max(1, int(round(meta.duration_s * eff_fps)))
    else:
        total_frames = max(1, meta.nb_frames or int(round(meta.duration_s * eff_fps)))
    fps_label = f"{fps:.2f} fps -> {eff_fps:.2f} fps" if use_sample_fps else f"{fps:.2f} fps"
    _log(
        f"[1/6] Probing video: {vpath.name} ({meta.width}x{meta.height} @ {fps_label}, "
        f"{_fmt_duration(meta.duration_s)}, ~{total_frames} frames)",
        verbose,
    )

    t0 = time.perf_counter()
    _log("[2/6] Extracting median background (17 samples)...", verbose)
    sample_frames = sample_video_frames(
        vpath, num_samples=17, start_s=start_s, duration_s=duration_s, metadata=meta
    )
    median_bg = np.median(np.stack(sample_frames, axis=0), axis=0).astype(np.uint8)
    _log(f"  done in {_fmt_duration(time.perf_counter() - t0)}", verbose)

    t0 = time.perf_counter()
    if calibration_path is not None and Path(calibration_path).exists():
        cal = CalibrationData.model_validate_json(Path(calibration_path).read_text(encoding="utf-8"))
        _log(
            f"[3/6] Court calibration: loaded {calibration_path} (RMS={cal.reprojection_error_px:.2f} px)",
            verbose,
        )
    else:
        _log("[3/6] Court calibration: auto-detecting court lines...", verbose)
        _, cal, diag = auto_detect_court(median_bg)
        if cal is None:
            raise RuntimeError(
                f"Auto court calibration failed ({diag}). Run `goodminton calibrate-ui {vpath}` first."
            )
        (out_dir / "calibration.json").write_text(cal.model_dump_json(indent=2), encoding="utf-8")
        _log(
            f"  auto-calibrated in {_fmt_duration(time.perf_counter() - t0)} "
            f"(RMS={cal.reprojection_error_px:.2f} px) -> {out_dir / 'calibration.json'}",
            verbose,
        )

    # 1. Audio extraction & optional acoustic hit onset detection
    pcm: np.ndarray | None = None
    audio_hits = []
    if meta.has_audio and (cfg.enable_scoring or cfg.enable_playtime):
        t0 = time.perf_counter()
        _log("[Audio] Extracting 48 kHz PCM audio...", verbose)
        pcm = extract_audio_pcm(
            vpath, sr=cfg.audio_sample_rate, start_s=start_s, duration_s=duration_s
        )
        if cfg.enable_scoring:
            audio_hits = detect_audio_hits(
                pcm,
                sr=cfg.audio_sample_rate,
                start_s=start_s,
                low_hz=cfg.audio_bandpass_low_hz,
                high_hz=cfg.audio_bandpass_high_hz,
                min_gap_s=cfg.audio_min_hit_gap_s,
                prominence_sigma=cfg.audio_peak_prominence,
            )
            _log(f"  found {len(audio_hits)} audio onsets in {_fmt_duration(time.perf_counter() - t0)}", verbose)
        else:
            _log(f"  extracted in {_fmt_duration(time.perf_counter() - t0)}", verbose)
    elif not cfg.enable_scoring and not cfg.enable_playtime:
        _log("[Audio] Skipped (scoring & playtime disabled)", verbose)

    # 2 & 3. Single-pass batched video decoding for players + shuttlecock tracking
    eff_device = resolve_torch_device(cfg.device)
    use_pose = bool(cfg.enable_pose)
    if use_sample_fps:
        max_occ_frames = max(12, int(round(cfg.player_max_occlusion_frames * (eff_fps / 30.0))))
        smooth_win = max(3, int(round(cfg.player_smooth_window * (eff_fps / 30.0))) | 1)
        hampel_win = max(3, int(round(cfg.player_hampel_window * (eff_fps / 30.0))) | 1)
    else:
        max_occ_frames = cfg.player_max_occlusion_frames
        smooth_win = cfg.player_smooth_window
        hampel_win = cfg.player_hampel_window

    p_det: PlayerDetectorBackend = player_detector or YoloPosePlayerDetector(
        det_model_name=cfg.yolo_det_model,
        model_name=cfg.yolo_model,
        device=eff_device,
        conf=cfg.player_conf,
        iou=cfg.player_iou,
        imgsz=cfg.player_imgsz,
        far_imgsz=cfg.player_far_imgsz,
        runoff_x_m=cfg.court_runoff_x_m,
        runoff_y_m=cfg.court_runoff_y_m,
        max_per_side=cfg.max_players_per_side,
        max_occlusion_frames=max_occ_frames,
        model_cache_dir=cfg.model_cache_dir,
        enable_pose=use_pose,
    )

    if cfg.match_type in ("singles", "doubles"):
        resolved_match_type: MatchType = cfg.match_type  # type: ignore[assignment]
        if hasattr(p_det, "set_max_per_side"):
            p_det.set_max_per_side(1 if resolved_match_type == "singles" else cfg.max_players_per_side)  # type: ignore[attr-defined]
        _log(f"  [MatchType] Configured: {resolved_match_type}", verbose)
    elif hasattr(p_det, "detect_raw_batch") and sample_frames:
        raw_samples = p_det.detect_raw_batch(sample_frames, cal, include_pose=False)  # type: ignore[attr-defined]
        resolved_match_type, mt_diag = detect_match_type(raw_samples, cal)
        if hasattr(p_det, "set_max_per_side"):
            p_det.set_max_per_side(1 if resolved_match_type == "singles" else cfg.max_players_per_side)  # type: ignore[attr-defined]
        _log(
            f"  [MatchType] Auto-detected {resolved_match_type} "
            f"(samples={int(mt_diag['active_frames'])}, med_players={mt_diag['median_total']:.1f}, "
            f"frac>=3={mt_diag['frac_ge3']:.2f})",
            verbose,
        )
    else:
        resolved_match_type = "singles" if cfg.max_players_per_side == 1 else "doubles"

    if shuttle_tracker is not None:
        s_trk: ShuttleTrackerBackend | None = shuttle_tracker
    elif cfg.shuttle_backend == "none":
        s_trk = None
    elif cfg.shuttle_backend == "motion":
        s_trk = MotionBlobShuttleTracker()
    else:
        s_trk = TrackNetV3OnnxTracker(
            model_cache_dir=cfg.model_cache_dir,
            preprocess_mode=cfg.tracknet_preprocess,
            conf_threshold=cfg.tracknet_conf_threshold,
            device=eff_device,
        )

    use_batch_players = hasattr(p_det, "detect_batch")
    use_chunk_shuttle = s_trk is not None and hasattr(s_trk, "process_frames_chunk")
    if use_chunk_shuttle and hasattr(s_trk, "reset_stream"):
        s_trk.reset_stream()  # type: ignore[union-attr]

    tn_provider = "disabled" if s_trk is None else "n/a"
    if s_trk is not None and hasattr(s_trk, "ensure_ready"):
        try:
            tn_provider = str(s_trk.ensure_ready())
        except Exception:
            tn_provider = "error"

    frame_players: list[FramePlayers] = []
    raw_shuttle = []
    batch_size = max(8, (cfg.player_batch_size // 8) * 8)
    _log(
        f"[4/6] Tracking players & shuttlecock (device={eff_device}, "
        f"pose={'on' if use_pose else 'off'}, "
        f"fp16={'on' if getattr(p_det, 'use_half', False) else 'off'}, "
        f"tracknet={tn_provider}, batch={batch_size}, ~{total_frames} frames)...",
        verbose,
    )
    track_t0 = time.perf_counter()
    last_track_log = 0.0

    buf_frames: list[np.ndarray] = []
    buf_idx: list[int] = []
    buf_ts: list[float] = []

    def _flush_batch() -> None:
        nonlocal last_track_log
        if not buf_frames:
            return
        if use_batch_players:
            p_batch = p_det.detect_batch(buf_frames, buf_idx, buf_ts, cal)  # type: ignore[attr-defined]
            for f_i, t_s, pl in zip(buf_idx, buf_ts, p_batch):
                frame_players.append(
                    FramePlayers(frame_idx=f_i, timestamp_s=round(t_s, 4), players=pl)
                )
        else:
            for f_i, t_s, fr in zip(buf_idx, buf_ts, buf_frames):
                pl = p_det.detect_frame(fr, f_i, t_s, cal)
                frame_players.append(
                    FramePlayers(frame_idx=f_i, timestamp_s=round(t_s, 4), players=pl)
                )
        if use_chunk_shuttle:
            if isinstance(s_trk, TrackNetV3OnnxTracker):
                batch_player_boxes = [
                    [(p.team, p.bbox_xyxy) for p in fp.players]
                    for fp in frame_players[-len(buf_frames) :]
                ]
                raw_shuttle.extend(
                    s_trk.process_frames_chunk(
                        buf_frames,
                        buf_idx,
                        buf_ts,
                        median_bg,
                        cal,
                        player_boxes=batch_player_boxes,
                    )
                )
            else:
                raw_shuttle.extend(
                    s_trk.process_frames_chunk(buf_frames, buf_idx, buf_ts, median_bg, cal)  # type: ignore[attr-defined]
                )
        buf_frames.clear()
        buf_idx.clear()
        buf_ts.clear()

        now = time.perf_counter()
        done = len(frame_players)
        if last_track_log == 0.0 or (now - last_track_log) >= 5.0:
            elapsed = max(1e-3, now - track_t0)
            proc_fps = done / elapsed
            pct = min(100.0, 100.0 * done / total_frames)
            eta = max(0.0, (total_frames - done) / max(1e-3, proc_fps))
            _log(
                f"  [Track] {done}/{total_frames} frames ({pct:.1f}%) | "
                f"{proc_fps:.1f} fps | elapsed {_fmt_duration(elapsed)} | ETA {_fmt_duration(eta)}",
                verbose,
            )
            last_track_log = now

    with VideoReader(
        vpath, start_s=start_s, duration_s=duration_s, metadata=meta, sample_fps=cfg.sample_fps
    ) as reader:
        for f_idx, ts, frame in reader:
            buf_frames.append(frame)
            buf_idx.append(f_idx)
            buf_ts.append(ts)
            if len(buf_frames) >= batch_size:
                _flush_batch()
        _flush_batch()

    track_elapsed = max(1e-3, time.perf_counter() - track_t0)
    _log(
        f"  [Track] Done: {len(frame_players)} frames in {_fmt_duration(track_elapsed)} "
        f"({len(frame_players) / track_elapsed:.1f} fps)",
        verbose,
    )

    t0 = time.perf_counter()
    _log("[5/6] Refining player tracks & cleaning shuttle trajectory...", verbose)
    frame_hists = (
        p_det.get_frame_appearance_history()
        if hasattr(p_det, "get_frame_appearance_history")
        else None
    )
    team_anchors = (
        p_det.get_team_anchors()
        if hasattr(p_det, "get_team_anchors")
        else None
    )
    frame_depth_unreliable = (
        p_det.get_frame_depth_unreliable()
        if hasattr(p_det, "get_frame_depth_unreliable")
        else None
    )
    frame_players = refine_player_tracks(
        frame_players,
        calibration=cal,
        frame_hists=frame_hists,
        team_anchors=team_anchors,
        max_gap_frames=max_occ_frames,
        runoff_x_m=cfg.court_runoff_x_m,
        runoff_y_m=cfg.court_runoff_y_m,
        smooth_window=smooth_win,
        hampel_window=hampel_win,
        frame_depth_unreliable=frame_depth_unreliable,
        max_speed_mps=cfg.player_max_speed_mps,
        kinematic_sigma_px=cfg.player_kinematic_sigma_px,
        kinematic_sigma_acc=cfg.player_kinematic_sigma_acc,
    )

    if s_trk is None:
        shuttle_track = []
    else:
        if not use_chunk_shuttle:
            raw_shuttle = s_trk.track_video(
                vpath,
                metadata=meta,
                median_bg_bgr=median_bg,
                calibration=cal,
                start_s=start_s,
                duration_s=duration_s,
            )
        shuttle_track = clean_shuttle_track(
            raw_shuttle,
            frame_players=frame_players,
            min_conf=cfg.tracknet_conf_threshold,
            audio_hits=audio_hits,
        )
        shuttle_track = reconstruct_shuttle_3d_track(
            shuttle_track,
            frame_players,
            cal,
            v_terminal=cfg.shuttle_terminal_velocity_mps,
        )
    _log(f"  done in {_fmt_duration(time.perf_counter() - t0)}", verbose)

    # 3b. Active playtime segmentation (independent of experimental scoring)
    playtime_segments = []
    total_playtime_s = 0.0
    total_idle_s = 0.0
    playtime_ratio = 0.0
    playtime_method = ""
    if cfg.enable_playtime:
        pt_res = detect_playtime(
            frame_players=frame_players,
            shuttle_track=shuttle_track,
            audio_pcm=pcm,
            audio_sr=cfg.audio_sample_rate,
            audio_hits=audio_hits if pcm is None else None,
            start_s=start_s,
            duration_s=duration_s,
            bin_s=cfg.playtime_bin_s,
            min_segment_s=cfg.playtime_min_segment_s,
            min_idle_gap_s=cfg.playtime_min_idle_gap_s,
        )
        playtime_segments = pt_res.segments
        total_playtime_s = pt_res.total_playtime_s
        total_idle_s = pt_res.total_idle_s
        playtime_ratio = pt_res.playtime_ratio
        playtime_method = pt_res.method
        if not audio_hits and pt_res.audio_hits:
            audio_hits = pt_res.audio_hits
        total_span = total_playtime_s + total_idle_s
        _log(
            f"  [Playtime] {len(playtime_segments)} active rallies | "
            f"{_fmt_duration(total_playtime_s)} / {_fmt_duration(total_span)} "
            f"({100.0 * playtime_ratio:.1f}%) [{playtime_method}]",
            verbose,
        )

    # 4. Hit detection, 3D speed, rally FSM & scoring (optional)
    if cfg.enable_scoring:
        hits = detect_hits(
            shuttle_track=shuttle_track,
            frame_players=frame_players,
            audio_hits=audio_hits,
            calibration=cal,
            audio_window_s=cfg.hit_audio_window_s,
            dedup_window_s=cfg.hit_dedup_window_s,
        )
        rallies = segment_rallies(
            shuttle_track=shuttle_track,
            hits=hits,
            frame_players=frame_players,
            calibration=cal,
            min_duration_s=cfg.rally_min_duration_s,
            min_hits=cfg.rally_min_hits,
            gap_end_s=cfg.rally_gap_end_s,
            v_terminal=cfg.shuttle_terminal_velocity_mps,
        )

        # 5. Point attribution & scoring
        refiner = score_refiner or NoOpScoreRefiner()
        points = score_rallies(
            rallies,
            video_path=vpath,
            frame_players=frame_players,
            refiner=refiner,
            match_type=resolved_match_type,
        )

        all_launch = [
            s.launch_speed_kmh
            for r in rallies
            for s in r.shots
            if s.launch_speed_kmh is not None
        ]
        all_avg = [
            s.avg_speed_kmh
            for r in rallies
            for s in r.shots
            if s.avg_speed_kmh is not None
        ]
        peak_speed = round(max(all_launch), 1) if all_launch else None
        avg_speed = round(float(np.mean(all_avg)), 1) if all_avg else None
    else:
        hits = []
        rallies = []
        points = []
        peak_speed = None
        avg_speed = None

    analysis = MatchAnalysis(
        video=meta,
        calibration=cal,
        match_type=resolved_match_type,
        rally_count=len(rallies),
        final_score_near=points[-1].near_score if points else 0,
        final_score_far=points[-1].far_score if points else 0,
        peak_shuttle_speed_kmh=peak_speed,
        avg_shuttle_speed_kmh=avg_speed,
        rallies=rallies,
        points=points,
        hits=hits,
        audio_hits=audio_hits,
        shuttle_track=shuttle_track,
        frame_players=frame_players,
        player_names=dict(cfg.player_names),
        playtime_segments=playtime_segments,
        total_playtime_s=total_playtime_s,
        total_idle_s=total_idle_s,
        playtime_ratio=playtime_ratio,
        playtime_method=playtime_method,
    )

    _log(f"[6/6] Exporting analysis JSON/CSV to {out_dir}...", verbose)
    export_match_analysis(analysis, out_dir)
    if cfg.generate_heatmap:
        heatmap_path = out_dir / "heatmap.png"
        render_player_heatmap(
            analysis,
            heatmap_path,
            player_names=cfg.player_names,
            video_path=vpath,
            playtime_only=cfg.playtime_heatmap_only,
        )
        _log(f"  [Heatmap] Saved court movement heatmap -> {heatmap_path}", verbose)
    if render_video:
        render_annotated_video(
            vpath,
            out_dir / "annotated.mp4",
            analysis,
            start_s=start_s,
            duration_s=duration_s,
            video_encoder=cfg.video_encoder,
            show_score_hud=cfg.enable_scoring,
            player_names=cfg.player_names,
            court_overlay_alpha=cfg.court_overlay_alpha,
            show_minimap_shuttle=cfg.show_minimap_shuttle,
            show_playtime_hud=cfg.enable_playtime,
            verbose=verbose,
        )

    _log(f"Pipeline finished in {_fmt_duration(time.perf_counter() - run_t0)}.", verbose)
    return analysis
