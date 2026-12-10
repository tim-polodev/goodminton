"""Multimodal active-playtime segmentation (excluding idle breaks between rallies)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from goodminton.core.config import PipelineConfig
from goodminton.core.types import (
    AudioHit,
    FramePlayers,
    MatchAnalysis,
    PlaytimeSegment,
    ShuttlePoint,
)
from goodminton.video.audio import detect_audio_hits, extract_audio_pcm

_SLOTS = ("Near-1", "Near-2", "Far-1", "Far-2")


@dataclass
class PlaytimeResult:
    """Result of multimodal active-playtime segmentation."""

    segments: list[PlaytimeSegment] = field(default_factory=list)
    method: str = "none"
    total_playtime_s: float = 0.0
    total_idle_s: float = 0.0
    playtime_ratio: float = 0.0
    audio_hits: list[AudioHit] = field(default_factory=list)


def is_timestamp_in_playtime(ts: float, segments: list[PlaytimeSegment]) -> bool:
    """Return True if timestamp `ts` lies within any active playtime segment."""
    for seg in segments:
        if seg.start_s <= ts <= seg.end_s:
            return True
    return False


def cumulative_playtime_at(ts: float, segments: list[PlaytimeSegment]) -> float:
    """Return accumulated active playtime (seconds) up to timestamp `ts`."""
    total = 0.0
    for seg in segments:
        if ts <= seg.start_s:
            break
        if ts >= seg.end_s:
            total += seg.duration_s
        else:
            total += max(0.0, ts - seg.start_s)
            break
    return total


def filter_active_frames(
    frame_players: list[FramePlayers],
    segments: list[PlaytimeSegment],
) -> list[FramePlayers]:
    """Keep only FramePlayers entries whose timestamp falls inside `segments`."""
    if not frame_players or not segments:
        return []
    starts = np.array([s.start_s for s in segments], dtype=np.float64)
    ends = np.array([s.end_s for s in segments], dtype=np.float64)
    active: list[FramePlayers] = []
    for fp in frame_players:
        ts = fp.timestamp_s
        idx = int(np.searchsorted(starts, ts, side="right")) - 1
        if idx >= 0 and ts <= ends[idx]:
            active.append(fp)
    return active


def _smooth_box(x: np.ndarray, win_s: float, bin_s: float) -> np.ndarray:
    k = max(1, int(round(win_s / bin_s)))
    if k <= 1 or x.size == 0:
        return x.copy()
    return np.convolve(x, np.ones(k, dtype=np.float64) / k, mode="same")


def _extract_player_bin_features(
    fps_sorted: list[FramePlayers],
    t_bin: np.ndarray,
    bin_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate player speeds and court positions onto uniform `t_bin` grid."""
    m = t_bin.size
    if not fps_sorted or m < 2:
        zeros = np.zeros(m, dtype=np.float64)
        return zeros, zeros, zeros

    fp_ts = np.array([fp.timestamp_s for fp in fps_sorted], dtype=np.float64)
    n_fp = len(fps_sorted)
    spd = np.zeros((n_fp, 4), dtype=np.float64)
    cx = np.full((n_fp, 4), np.nan, dtype=np.float64)
    cy = np.full((n_fp, 4), np.nan, dtype=np.float64)

    for i, fp in enumerate(fps_sorted):
        for p in fp.players:
            if p.slot_label in _SLOTS:
                s = _SLOTS.index(p.slot_label)
                spd[i, s] = float(p.speed_mps)
                cx[i, s] = float(p.court_xy[0])
                cy[i, s] = float(p.court_xy[1])

    spd_b = np.zeros((m, 4), dtype=np.float64)
    cx_b = np.full((m, 4), np.nan, dtype=np.float64)
    cy_b = np.full((m, 4), np.nan, dtype=np.float64)
    for s in range(4):
        if n_fp == 1:
            spd_b[:, s] = spd[0, s]
        else:
            spd_b[:, s] = np.interp(t_bin, fp_ts, spd[:, s])
        ok = ~np.isnan(cx[:, s])
        if int(np.sum(ok)) >= 2:
            cx_b[:, s] = np.interp(t_bin, fp_ts[ok], cx[ok, s])
            cy_b[:, s] = np.interp(t_bin, fp_ts[ok], cy[ok, s])

    vx_b = np.gradient(cx_b, bin_s, axis=0)
    vy_b = np.gradient(cy_b, bin_s, axis=0)
    ax_b = np.gradient(vx_b, bin_s, axis=0)
    ay_b = np.gradient(vy_b, bin_s, axis=0)
    acc_b = np.clip(np.nan_to_num(np.hypot(ax_b, ay_b), nan=0.0), 0.0, 15.0)

    max_spd_b = np.max(spd_b, axis=1)
    fast_cnt_b = np.sum(spd_b > 1.5, axis=1).astype(np.float64)
    both_acc_b = np.minimum(np.max(acc_b[:, :2], axis=1), np.max(acc_b[:, 2:], axis=1))
    return max_spd_b, fast_cnt_b, both_acc_b


def _extract_audio_bin_features(
    audio_pcm: np.ndarray | None,
    audio_sr: int,
    audio_hits: list[AudioHit] | None,
    t0: float,
    m: int,
    bin_s: float,
) -> tuple[bool, list[AudioHit], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute binned acoustic hit rate and normalized 1.5-8 kHz transient flux."""
    ah_rate_b = np.zeros(m, dtype=np.float64)
    flux_llr_b = np.zeros(m, dtype=np.float64)

    has_pcm = audio_pcm is not None and audio_pcm.size >= int(0.5 * audio_sr)
    if has_pcm and audio_pcm is not None:
        det_ah = detect_audio_hits(
            audio_pcm,
            sr=audio_sr,
            start_s=t0,
            prominence_sigma=1.8,
            min_gap_s=0.18,
        )
        nyq = 0.5 * audio_sr
        lo = max(50.0, min(1500.0, nyq * 0.9)) / nyq
        hi = max(lo + 0.05, min(8000.0, nyq * 0.95)) / nyq
        sos = butter(4, [lo, hi], btype="bandpass", output="sos")
        filt = sosfiltfilt(sos, audio_pcm.astype(np.float64))
        hop = max(1, int(0.005 * audio_sr))
        win = max(hop, int(0.015 * audio_sr))
        rms = np.sqrt(
            np.maximum(np.convolve(filt * filt, np.ones(win, dtype=np.float64) / win, mode="same")[::hop], 0.0)
        )
        flux = np.maximum(np.diff(rms, prepend=rms[0]), 0.0)
        n_hop = flux.size
        hop_s = hop / float(audio_sr)
        flux_b = np.zeros(m, dtype=np.float64)
        for b in range(m):
            j0 = int(b * bin_s / hop_s)
            j1 = min(n_hop, int((b + 1) * bin_s / hop_s))
            if j1 > j0:
                flux_b[b] = float(np.max(flux[j0:j1]))
        q25 = float(np.percentile(flux_b, 25)) + 1e-9
        q95 = float(np.percentile(flux_b, 95)) + 1e-9
        flux_rel = np.log1p(flux_b / q25) / max(1.0, np.log1p(q95 / q25))
        flux_llr_b = np.clip((flux_rel - 0.42) / 0.25, -1.5, 1.5)
    elif audio_hits:
        det_ah = list(audio_hits)
    else:
        return False, [], ah_rate_b, flux_llr_b, np.zeros(0), np.zeros(0)

    ah_ts = np.array([h.timestamp_s for h in det_ah], dtype=np.float64)
    ah_snr = np.array([h.snr for h in det_ah], dtype=np.float64)
    for t in ah_ts:
        bi = int(np.clip((t - t0) / bin_s, 0, m - 1))
        ah_rate_b[bi] += 1.0 / bin_s
    return True, det_ah, ah_rate_b, flux_llr_b, ah_ts, ah_snr


def _viterbi_2state(score: np.ndarray, switch_pen: float) -> np.ndarray:
    """Decode binary IDLE(0) / PLAY(1) state sequence via 2-state Viterbi DP."""
    m = score.size
    dp = np.zeros((m, 2), dtype=np.float64)
    ptr = np.zeros((m, 2), dtype=np.int32)
    dp[0, 0] = -score[0]
    dp[0, 1] = score[0]
    for t in range(1, m):
        c00 = dp[t - 1, 0]
        c10 = dp[t - 1, 1] - switch_pen
        if c00 >= c10:
            dp[t, 0], ptr[t, 0] = c00 - score[t], 0
        else:
            dp[t, 0], ptr[t, 0] = c10 - score[t], 1

        c11 = dp[t - 1, 1]
        c01 = dp[t - 1, 0] - switch_pen
        if c11 >= c01:
            dp[t, 1], ptr[t, 1] = c11 + score[t], 1
        else:
            dp[t, 1], ptr[t, 1] = c01 + score[t], 0

    st = np.zeros(m, dtype=np.int32)
    st[-1] = int(np.argmax(dp[-1]))
    for t in range(m - 1, 0, -1):
        st[t - 1] = ptr[t, st[t]]
    return st


def _build_shuttle_flights(sh_vis_ts: np.ndarray, max_gap_s: float = 0.45, min_pts: int = 3) -> list[tuple[float, float]]:
    """Group visible shuttle detections into contiguous ballistic flights."""
    flights: list[tuple[float, float]] = []
    if sh_vis_ts.size < min_pts:
        return flights
    fs_i = 0
    for i in range(1, sh_vis_ts.size):
        if sh_vis_ts[i] - sh_vis_ts[i - 1] > max_gap_s:
            if i - fs_i >= min_pts:
                flights.append((float(sh_vis_ts[fs_i]), float(sh_vis_ts[i - 1])))
            fs_i = i
    if sh_vis_ts.size - fs_i >= min_pts:
        flights.append((float(sh_vis_ts[fs_i]), float(sh_vis_ts[-1])))
    return flights


def detect_playtime(
    frame_players: list[FramePlayers],
    shuttle_track: list[ShuttlePoint] | None = None,
    audio_pcm: np.ndarray | None = None,
    audio_sr: int = 48000,
    audio_hits: list[AudioHit] | None = None,
    start_s: float = 0.0,
    duration_s: float | None = None,
    bin_s: float = 0.2,
    min_segment_s: float = 1.5,
    min_idle_gap_s: float = 1.8,
) -> PlaytimeResult:
    """Detect active playtime segments from shuttle, audio, and player kinematics."""
    fps_sorted = sorted(frame_players, key=lambda fp: fp.timestamp_s) if frame_players else []
    if fps_sorted:
        t0 = float(fps_sorted[0].timestamp_s)
        t1 = float(fps_sorted[-1].timestamp_s)
    elif duration_s is not None and duration_s > 0:
        t0 = float(start_s)
        t1 = float(start_s + duration_s)
    else:
        return PlaytimeResult()

    total_span_s = max(0.0, t1 - t0)
    m = int(np.ceil(total_span_s / bin_s)) if total_span_s > 0 else 0
    if total_span_s < min_segment_s or m < 2:
        return PlaytimeResult(total_idle_s=round(total_span_s, 3))

    t_bin = t0 + (np.arange(m, dtype=np.float64) + 0.5) * bin_s

    # Stage 1: Physically-anchored multimodal evidence
    max_spd_b, fast_cnt_b, both_acc_b = _extract_player_bin_features(fps_sorted, t_bin, bin_s)
    has_audio, det_ah, ah_rate_b, flux_llr_b, ah_ts, ah_snr = _extract_audio_bin_features(
        audio_pcm, audio_sr, audio_hits, t0, m, bin_s
    )
    sh_trk = shuttle_track or []
    has_shuttle = bool(sh_trk) and any(sp.visible for sp in sh_trk)

    win_p = 1.8 if has_shuttle else 1.6
    pl_th = 0.14 if has_shuttle else 0.16
    ah_th = 0.22 if has_shuttle else 0.26
    s_player = (
        0.90 * np.clip((_smooth_box(fast_cnt_b, win_p, bin_s) - pl_th) / 0.25, -1.2, 1.8)
        + 0.45 * np.clip((_smooth_box(both_acc_b, win_p, bin_s) - 1.70) / 0.85, -1.0, 1.5)
    )
    s_audio = (
        1.10 * np.clip((_smooth_box(ah_rate_b, 2.2, bin_s) - ah_th) / 0.28, -1.2, 2.0)
        + 0.55 * _smooth_box(flux_llr_b, win_p, bin_s)
    )
    sh_vis_b = np.zeros(m, dtype=np.float64)
    sh_vis_ts = np.zeros(0, dtype=np.float64)
    if has_shuttle:
        sh_ts_all = np.array([sp.timestamp_s for sp in sh_trk], dtype=np.float64)
        sh_v_all = np.array([1.0 if sp.visible else 0.0 for sp in sh_trk], dtype=np.float64)
        sh_vis_ts = np.sort(sh_ts_all[sh_v_all > 0.5])
        b_idx = np.clip(((sh_ts_all - t0) / bin_s).astype(np.int64), 0, m - 1)
        counts = np.bincount(b_idx, minlength=m)
        sums = np.bincount(b_idx, weights=sh_v_all, minlength=m)
        sh_vis_b = np.divide(sums, np.maximum(counts, 1))
    s_shuttle = 1.25 * np.clip((_smooth_box(sh_vis_b, 1.6, bin_s) - 0.22) / 0.26, -1.2, 1.8)

    if has_shuttle and has_audio:
        method = "tier1_full"
        s_shuttle_gated = np.where(
            (s_shuttle > 0.0) & (s_audio < -0.4) & (s_player < -0.4),
            s_shuttle * 0.45,
            s_shuttle,
        )
        score = s_shuttle_gated + 0.90 * s_audio + 0.75 * s_player
        switch_pen = 7.0
    elif has_audio:
        method = "tier2_audio_player"
        score = 1.15 * s_audio + 1.05 * s_player
        switch_pen = 6.0
    elif has_shuttle:
        method = "tier2_shuttle_player"
        score = 1.30 * s_shuttle + 0.85 * s_player
        switch_pen = 7.0
    else:
        method = "tier3_player_only"
        score = 1.20 * s_player
        switch_pen = 6.0

    # Stage 2: 2-state Viterbi core decoder + small idle-gap merge
    st = _viterbi_2state(score, switch_pen=switch_pen)
    edges = np.diff(np.concatenate([[0], st, [0]]))
    raw_cores = [
        (t0 + int(s) * bin_s, min(t1, t0 + int(e) * bin_s))
        for s, e in zip(np.where(edges == 1)[0], np.where(edges == -1)[0])
    ]
    merged: list[tuple[float, float]] = []
    for cs, ce in raw_cores:
        if merged and (cs - merged[-1][1]) < min_idle_gap_s:
            merged[-1] = (merged[-1][0], ce)
        else:
            merged.append((cs, ce))

    # Stage 3: Physics-aware boundary snapping & toss-back rejection
    flights = _build_shuttle_flights(sh_vis_ts) if has_shuttle else []
    fp_ts_arr = np.array([fp.timestamp_s for fp in fps_sorted], dtype=np.float64)
    fp_frames_arr = np.array([fp.frame_idx for fp in fps_sorted], dtype=np.int64)

    segments: list[PlaytimeSegment] = []
    for idx_seg, (cs, ce) in enumerate(merged):
        is_first = idx_seg == 0
        is_last = idx_seg == len(merged) - 1
        prev_end = segments[-1].end_s if segments else t0
        next_start = merged[idx_seg + 1][0] if not is_last else t1

        # 3a. Start boundary snapping
        if has_shuttle:
            search_lo = t0 if is_first and (cs - 1.6) <= t0 else max(prev_end + 1.2, cs - 1.6)
            if not segments:
                search_lo = max(t0, cs - 1.6)
            core_flights = [f for f in flights if f[1] >= cs - 0.3 and f[0] <= ce + 0.2]
            core_ah = ah_ts[(ah_ts >= cs - 0.6) & (ah_ts <= ce)] if has_audio else np.zeros(0)
            start_cands: list[float] = []
            if core_flights:
                start_cands.append(core_flights[0][0] - 0.45)
            if core_ah.size > 0:
                start_cands.append(float(core_ah[0]) - 0.35)
            if start_cands:
                new_s = max(search_lo, min(cs + 0.4, min(start_cands)))
            else:
                new_s = max(search_lo, cs - 0.4)
        else:
            search_lo = max(t0 if not segments else prev_end + 1.0, cs - 1.6)
            b_lo = int(np.clip((search_lo - t0) / bin_s, 0, m - 1))
            b_hi = int(np.clip((min(ce, cs + 0.4) - t0) / bin_s, 0, m - 1))
            new_s = max(search_lo, cs - 0.6)
            if b_hi >= b_lo:
                sub_spd = max_spd_b[b_lo : b_hi + 1]
                min_val = float(np.min(sub_spd))
                if min_val < 1.05:
                    trough_offsets = np.where(sub_spd <= min_val + 0.08)[0]
                    min_b = b_lo + int(trough_offsets[-1])
                    new_s = t0 + min_b * bin_s
            if has_audio:
                core_ah = ah_ts[(ah_ts >= search_lo) & (ah_ts <= min(ce, cs + 0.4))]
                if core_ah.size > 0:
                    new_s = max(search_lo, min(new_s, float(core_ah[0]) - 0.35))

        # 3b. End boundary snapping (pruning idle toss-backs & faint pops)
        search_hi = t1 if is_last else min(next_start - 1.2, ce + 1.2)
        if has_shuttle:
            core_flights = [f for f in flights if f[1] >= cs - 0.3 and f[0] <= ce + 0.2]
            clean_flights: list[tuple[float, float]] = []
            for f in core_flights:
                if not clean_flights:
                    clean_flights.append(f)
                    continue
                gap = f[0] - clean_flights[-1][1]
                has_strong_ah = bool(
                    has_audio
                    and np.any((ah_ts >= f[0] - 0.2) & (ah_ts <= f[1] + 0.2) & (ah_snr >= 3.5))
                )
                bf0 = int(np.clip((f[0] - t0) / bin_s, 0, m - 1))
                bf1 = int(np.clip((f[1] - t0) / bin_s, bf0 + 1, m))
                has_burst = float(np.max(max_spd_b[bf0:bf1])) > 1.6
                if gap > 0.65 and not has_strong_ah and not has_burst:
                    break
                clean_flights.append(f)

            end_cands: list[float] = []
            if clean_flights:
                last_fl_end = clean_flights[-1][1]
                end_cands.append(last_fl_end + 0.40)
                if has_audio:
                    mask_tail = (ah_ts >= cs) & (ah_ts <= ce) & (
                        (ah_snr >= 4.0) | (np.abs(ah_ts - last_fl_end) <= 0.9)
                    )
                    if np.any(mask_tail):
                        end_cands.append(float(np.max(ah_ts[mask_tail])) + 0.55)
            elif has_audio:
                strong_ah = ah_ts[(ah_ts >= cs) & (ah_ts <= ce) & (ah_snr >= 4.0)]
                if strong_ah.size > 0:
                    end_cands.append(float(strong_ah[-1]) + 0.55)

            if end_cands:
                new_e = min(search_hi, max(new_s + 1.0, max(end_cands)))
            else:
                new_e = min(search_hi, ce + 0.30)
        elif method == "tier2_audio_player":
            tail_ah = ah_ts[(ah_ts >= max(cs, ce - 1.5)) & (ah_ts <= min(search_hi, ce + 0.4))]
            if tail_ah.size > 0:
                new_e = min(search_hi, max(ce, float(tail_ah[-1]) + 0.60))
            else:
                new_e = min(search_hi, ce + 0.35)
        else:
            new_e = min(search_hi, ce + 0.40)

        new_s = max(prev_end if segments else t0, min(new_s, t1))
        new_e = max(new_s, min(new_e, t1))
        dur = new_e - new_s
        if dur < min_segment_s:
            continue

        b0 = int(np.clip((new_s - t0) / bin_s, 0, m - 1))
        b1 = int(np.clip((new_e - t0) / bin_s, b0 + 1, m))
        n_ah = int(np.sum((ah_ts >= new_s) & (ah_ts <= new_e))) if has_audio else 0
        pk_spd = float(np.max(max_spd_b[b0:b1]))
        fast_frac = float(np.mean(fast_cnt_b[b0:b1] > 0.0))
        sh_frac = float(np.mean(sh_vis_b[b0:b1] > 0.1)) if has_shuttle else 0.0

        # 3c. Toss-back & stray noise rejection
        if has_audio:
            if n_ah == 0 and (fast_frac < 0.20 or (has_shuttle and sh_frac < 0.35)):
                continue
            if n_ah <= 1 and pk_spd < 1.75 and dur < 3.0:
                continue
        elif has_shuttle:
            if sh_frac < 0.25 and fast_frac < 0.20:
                continue
        else:
            if pk_spd < 1.65 and fast_frac < 0.20:
                continue

        if fp_ts_arr.size > 0:
            i_s = int(np.clip(np.searchsorted(fp_ts_arr, new_s, side="left"), 0, fp_frames_arr.size - 1))
            i_e = int(np.clip(np.searchsorted(fp_ts_arr, new_e, side="right") - 1, i_s, fp_frames_arr.size - 1))
            s_frame = int(fp_frames_arr[i_s])
            e_frame = int(fp_frames_arr[i_e])
        else:
            s_frame = 0
            e_frame = 0

        mean_core = float(np.mean(score[b0:b1]))
        conf = float(1.0 / (1.0 + np.exp(-mean_core)))

        segments.append(
            PlaytimeSegment(
                segment_idx=len(segments),
                start_s=round(new_s, 3),
                end_s=round(new_e, 3),
                duration_s=round(dur, 3),
                start_frame=s_frame,
                end_frame=e_frame,
                audio_hit_count=n_ah,
                peak_player_speed_mps=round(pk_spd, 2),
                shuttle_visible_ratio=round(sh_frac, 3),
                confidence=round(conf, 3),
            )
        )

    total_play = sum(seg.duration_s for seg in segments)
    total_play = min(total_span_s, total_play)
    total_idle = max(0.0, total_span_s - total_play)
    ratio = (total_play / total_span_s) if total_span_s > 0 else 0.0

    return PlaytimeResult(
        segments=segments,
        method=method,
        total_playtime_s=round(total_play, 3),
        total_idle_s=round(total_idle, 3),
        playtime_ratio=round(ratio, 4),
        audio_hits=det_ah,
    )


def recompute_playtime_for_analysis(
    analysis: MatchAnalysis,
    video_path: str | Path | None = None,
    config: PipelineConfig | None = None,
) -> MatchAnalysis:
    """Recompute active playtime segments on an existing MatchAnalysis without re-tracking."""
    cfg = config or PipelineConfig()
    vpath = Path(video_path) if video_path is not None else Path(analysis.video.path)

    pcm: np.ndarray | None = None
    if analysis.video.has_audio and vpath.exists():
        t_start = 0.0
        t_dur: float | None = None
        if analysis.frame_players:
            first_ts = float(analysis.frame_players[0].timestamp_s)
            last_ts = float(analysis.frame_players[-1].timestamp_s)
            if first_ts >= 1.0:
                t_start = first_ts
                t_dur = max(1.0, last_ts - first_ts + 0.5)
        try:
            pcm = extract_audio_pcm(
                vpath,
                sr=cfg.audio_sample_rate,
                start_s=t_start,
                duration_s=t_dur,
            )
        except Exception:
            pcm = None

    res = detect_playtime(
        frame_players=analysis.frame_players,
        shuttle_track=analysis.shuttle_track,
        audio_pcm=pcm,
        audio_sr=cfg.audio_sample_rate,
        audio_hits=analysis.audio_hits if pcm is None else None,
        start_s=float(analysis.frame_players[0].timestamp_s) if analysis.frame_players else 0.0,
        duration_s=analysis.video.duration_s,
        bin_s=cfg.playtime_bin_s,
        min_segment_s=cfg.playtime_min_segment_s,
        min_idle_gap_s=cfg.playtime_min_idle_gap_s,
    )

    analysis.playtime_segments = res.segments
    analysis.total_playtime_s = res.total_playtime_s
    analysis.total_idle_s = res.total_idle_s
    analysis.playtime_ratio = res.playtime_ratio
    analysis.playtime_method = res.method
    if not analysis.audio_hits and res.audio_hits:
        analysis.audio_hits = res.audio_hits
    return analysis
