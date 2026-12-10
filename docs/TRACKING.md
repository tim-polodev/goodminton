# Goodminton Tracking & Analytics Architecture

Goodminton analyzes stationary badminton doubles match videos (including rotated `9:16` wide-angle recordings) locally on Apple Silicon or on NVIDIA CUDA GPUs (including [Google Colab](COLAB.md)) without proprietary cloud APIs. Every physical measurement—court boundaries, player positions, 3D shuttlecock speed, rally segmentation, and scoring—traces back to a calibrated 3D BWF doubles court frame.

---

## 1. End-to-End Architecture

`run_analysis` in `src/goodminton/pipeline.py` orchestrates a **single-pass video decode** paired with batched neural inference, offline multi-frame refinement, optional audio-visual hit fusion/scoring (`enable_scoring=False` by default, opt-in via `--enable-scoring`), and hardware-accelerated annotated rendering with flushed `[1/6]`–`[6/6]` stage/FPS/ETA logging:

```mermaid
flowchart TD
    V["Input Video + Audio"] --> M["Median Background Frame (17 samples) & Audio PCM (48 kHz)"]
    M --> C["Auto / Manual Court Calibration -> Camera Intrinsics & Extrinsics"]
    M --> A["Acoustic Hit Onset Detection (1.5-8 kHz Bandpass + MAD SNR)"]

    V --> R["Single-Pass Batched VideoReader (Auto-Rotate + BGR24)"]
    R -->|"Batch = 16/32 frames"| PD["YoloPosePlayerDetector (yolo11m FP32 + yolo11s-pose)"]
    R -->|"Chunk = 8 frames"| ST["TrackNetV3OnnxTracker (CUDA / CoreML / CPU)"]

    C --> PD
    C --> ST
    M --> ST

    PD --> TR["DoublesSlotTracker (Online Hungarian Re-ID + Hold)"]
    TR --> RF["refine_player_tracks (Viterbi Swap Fix + Gap Interp + Kinematic IRLS)"]
    ST --> SC["clean_shuttle_track (Static/Spike/Orphan Filter + Short-Gap Interp)"]

    RF -->|"enable_scoring=True"| HF["detect_hits (Shuttle Reversal + Wrist/BBox Proximity + Audio Match)"]
    SC --> HF
    A --> HF
    C --> HF

    HF --> FSM["segment_rallies + estimate_shot_speed_3d (RK4 3D Drag Solver)"]
    FSM --> SCR["score_rallies (Landing Classification + BWF Next-Server Cross-Check)"]
    SCR --> OUT["match_analysis.json / rallies.csv / shots.csv / heatmap.png / annotated.mp4"]
    RF --> OUT
    SC --> OUT
```

---

## 2. Court Calibration & 3D Geometry

### Canonical BWF Doubles Coordinate Frame (`src/goodminton/calibration/court_model.py`)
All 2D/3D spatial projections operate in right-handed BWF court meters:
- Origin `(0, 0, 0)`: near-left doubles corner.
- `+X` (`0.00 m` to `6.10 m`): left to right (`dl=0.00`, `sl=0.46`, `c=3.05`, `sr=5.64`, `dr=6.10`).
- `+Y` (`0.00 m` to `13.40 m`): near baseline toward far baseline (`near_base=0.00`, `near_long=0.76`, `near_short=4.72`, `net=6.70`, `far_short=8.68`, `far_long=12.64`, `far_base=13.40`).
- `+Z`: vertical height above floor (`Z = 0.0` floor, `NET_POST_HEIGHT_M = 1.55 m`, `NET_CENTER_HEIGHT_M = 1.524 m`).

### Automatic Court Detection (`src/goodminton/calibration/auto_detect.py`)
1. **Green Mat Segmentation**: Thresholds HSV (`H ∈ [35, 98]`, `S ≥ 30`, `V ≥ 35`), applies morphological open/close, keeps the largest connected component, and dilates by `21×21` px to retain boundary sidelines.
2. **White Line Extraction**: Applies a `19×19` LAB lightness (`L`) morphological top-hat filter masked to the green mat (`S < 95`, `L > 110`) to isolate court tape under uneven indoor lighting.
3. **Distortion-Aware Curve Fitting**: Extracts `HoughLinesP` segments and fits quadratic curves (`x(y)` for longitudinal lines, `y(x)` for transverse lines when span `> 180 px`, linear otherwise), post-merging duplicate parallel edges within `22 px`.
4. **Two-Stage BWF Hypothesis Matching**:
   - **Stage 1 (Fast Planar Screening)**: Enumerates valid monotonic line assignments across intersections (`>= 6` visible keypoints), runs multi-scale `cv2.solvePnPGeneric(..., SOLVEPNP_IPPE)` enforcing camera above floor (`Zcam > 0.1 m`) behind the near court (`Ycam < 2.0 m`, `-4.0 <= Xcam <= 10.1`), keeping hypotheses with `RMS < 48 px`.
   - **Stage 2 (Nonlinear Refinement)**: Optimizes `[log(fx), k1, k2, rvec, tvec]` via `scipy.optimize.least_squares` (`loss="soft_l1"`, `f_scale=4.0`), snaps all projected floor keypoints to bright line peaks, re-solves, and locates net post tops (`net_left_top`, `net_right_top`) along the net tape lightness profile.
- An optional FastAPI + HTML5 Canvas UI (`src/goodminton/web/app.py`, `src/goodminton/web/static/index.html`) previews auto-detected lines and allows manual refinement (`goodminton calibrate-ui`).

### Projection & Ray Casting (`src/goodminton/calibration/geometry.py`)
- `project_3d_to_pixel`: Projects `(N, 3)` meters into distorted `(u, v)` image pixels via `cv2.projectPoints`.
- `pixel_to_ray_3d`: Undistorts `(u, v)` with `cv2.undistortPoints` and transforms the normalized camera ray into world origin + unit direction vector.
- `pixel_to_court_xy(cal, u, v, z=0.0)`: Intersects the pixel ray with horizontal plane `Z = z` (floor projection when `z=0.0`, hip projection when `z=0.95`).
- `pixel_to_height_at_xy(cal, u, v, target_x, target_y)`: Computes vertical `Z` along the camera ray closest to vertical line `(target_x, target_y)` (used for wrist and shuttle hit heights).

---

## 3. Player Detection & Persistent 4-Slot Tracking

Player tracking splits into **two-scale court-guided detection** (`detector.py`), **online persistent slot association** (`DoublesSlotTracker` in `slot_tracker.py`), and **offline multi-frame refinement** (`refine_player_tracks` in `slot_tracker.py`).

### 3.1 Two-Scale Court-Guided Detection (`src/goodminton/players/detector.py`)
- **Court ROI & Far Zoom ROI (`_get_rois`)**: Projects 3D court bounds with runoff (`X ∈ [-1.6, 7.7] m`, `Y ∈ [-2.0, 14.8] m`, `Z ≤ 2.6 m`) for `court_roi`, plus a dedicated `far_roi` (`X ∈ [-1.4, 7.5] m`, `Y ∈ [6.0, 14.8] m`) to enlarge distant far-court players.
- **Batched Detection + Optional Pose Attachment (`detect_batch`, default batch `16`, `--batch-size 32` on L4/A100)**:
  1. `yolo11m.pt` on `court_crops` (`imgsz=960`, `iou=0.50`, `conf=0.14`, FP32 by default) — full-court person boxes.
  2. `yolo11m.pt` on `far_crops` (`imgsz=960`, `iou=0.62`, `conf=0.14`, FP32 by default) — zoomed far-court person boxes.
  3. `yolo11s-pose.pt` on `court_crops` (`imgsz=640`, `iou=0.55`, FP32 by default) — 17 COCO keypoints attached to person boxes via `_attach_pose_keypoints` (`IoU >= 0.40`). Enabled by default (`enable_pose=True`) because `DoublesSlotTracker` relies on hip keypoints (`kps[11], kps[12]`) during same-side teammate occlusions (pass `--no-pose` for faster draft runs).
- **Crop-Boundary & Duplicate Guards**:
  - `_filter_far_roi_dets`: Rejects `far_roi` detections whose bottom edge is clipped by an internal bottom boundary of `far_roi` (`fy1 < frame_h - 8 and by2 >= fy1 - 8.0`) or whose projected foot lands on the Near half (`Y < NET_Y_M - 0.8`), preventing amputated upper-body Near crops from overriding full `court_roi` Near boxes.
  - `_merge_court_and_far` & `_suppress_same_person_duplicates`: Prefers zoomed `far_dets`, merges duplicates when `IoU > 0.55` and floor distance `< 0.9 m`, and removes nested same-person boxes (`IoU >= 0.48` or `overlap_min >= 0.72` with `same_top`) while keeping genuine behind-player boxes.

### 3.2 Shoe-Sole Projection & Occlusion Handling (`src/goodminton/players/slot_tracker.py`)
- **Why shoe soles (`bbox y2`), not pose ankles**: Pose ankles sit ~14 px above shoe soles on far players (~`+0.96 m` depth shift) and toggle near the confidence threshold frame-to-frame. `_project_detection_court_xy` projects bottom-center `(x_mid, y2)` directly onto `Z = 0.0` (while retaining `keypoints_xyc` for `_estimate_wrist_height`), eliminating ankle-toggle depth jumps.
- **Per-Slot Height Calibration (`height_m_ema`)**: Unoccluded high-confidence detections (`conf >= 0.55`, no foreground overlap) estimate each player's physical height in meters via `pixel_to_height_at_xy`, smoothed into `slot.height_m_ema` (`[1.40, 1.95] m`, default `1.70 m`).
- **Distinguishing True Leg Occlusion from Bending / Progressive Drift**:
  - `_classify_bottom_occlusion` handles uninitialized / raw detections by comparing height strictly against the perspective-expected height `h_exp(cal, cx, cy)` for cross-net overlaps (`det_h < 0.72 * h_exp`) and waist/torso truncations for same-side overlaps (`det_h < 0.74 * h_exp` or `det_h < 0.56 * fg_h and y2 <= fy1 + 0.62 * fg_h`), avoiding false triggers simply because a foreground Near player is taller in pixels.
  - Each `_SlotState` maintains clean pre-overlap anchors (`last_unoverlapped_xy`, `last_unoverlapped_y2`, `last_unoverlapped_h`) updated only when `not fg_bottom_overlap`.
  - For initialized slots, `_is_slot_bottom_occluded` checks `ref_y2 = max(y2_pred, last_unoverlapped_y2)` and `ref_h = max(h_exp_ref, last_unoverlapped_h)`. It triggers on image-edge clipping (`bh < 0.76 * h_exp_slot`), same-side waist/torso truncation (`y2 < ref_y2 - 5.0`), OR foreground bottom overlap when any of three guards fires: (1) progressive upward foot shift (`y2 < ref_y2 - 5.0` and `bh < 0.94 * ref_h`), (2) severe height cut (`bh < 0.72 * h_exp_ref`), or (3) raw foot projection pushed past the far baseline (`raw_xy[1] > COURT_LENGTH_M + 0.35` when previously in-bounds). This stops slow 3–4 px/frame "boiling-frog" leg-occlusion drift behind a teammate without false-triggering when a player bends down with steady `y2` or stands unoccluded behind someone.
  - Instead of extrapolating `y1 + bbox_size_ema[1]` from stale pixel heights, leg-occluded initialized matches project horizontal `X` at `(x_mid, y2_pred)`, hold `Y` at `slot.xy[1]`, record the slot in `depth_unreliable` for offline smoothing, and freeze `bbox_size_ema`, `height_m_ema`, `last_unoverlapped_*`, and appearance histograms.

### 3.3 60-D Chromatic + Achromatic Appearance Re-ID
- `extract_appearance_descriptor`: Masks green court/curtain pixels (`H ∈ [35, 98]`, `S ≥ 35`) across two torso crops—**upper jersey** (`y ∈ [0.14, 0.48] bh`, `x ∈ [0.08, 0.92] bw`) and **lower shorts** (`y ∈ [0.48, 0.78] bh`, `x ∈ [0.15, 0.85] bw`). Each zone encodes a **30-D normalized histogram**:
  - Bins `0..23`: Chromatic (`S >= 50, V >= 35`) — `12` Hue × `2` Value bands (`V >= 125`).
  - Bins `24..29`: Achromatic (`black / grey / white`) — `6` Value bins (`0..255`).
- **Adaptive Per-Team Weighting (`_team_appearance_weights`)**: Measures clean upper vs. lower separation between teammates (`sep_u`, `sep_l`) and weights `w_u = clip((sep_u + 0.05) / (sep_u + sep_l + 0.10), 0.15, 0.85)` so whichever garment differs more (e.g., white vs. black shorts on Near; jersey sleeves vs. shorts on Far) dominates Bhattacharyya matching (`appearance_distance`).
- **Anchor Protection (`_update_slot_appearance`)**: Accumulates up to `30` unoccluded high-confidence (`>= 0.45`, `max_other_iou < 0.08`, away from frame edges) crops into a frozen `anchor_hist` plus an EMA (`0.92/0.08`). An anti-poisoning check blocks EMA updates whenever a crop is closer to the teammate's anchor than the slot's own anchor.

### 3.4 Online Assignment & Standing-Still Hold
- Detections inside court + runoff (`±1.4 m` X, `±2.0 m` Y) split at `Y = NET_Y_M` into `"near"` and `"far"` pools (`Near-1`, `Near-2`, `Far-1`, `Far-2`).
- `linear_sum_assignment` solves per-side slot-to-candidate assignment combining normalized court distance (`active_gate_base`: `1.45 m` Near / `1.65 m` Far, widening to `min(3.2, 1.5 + 0.08 * missed)` or `4.5 m` when appearance strongly matches), adaptive `appearance_distance`, `IoU`, and a `0.25` same-side X-crossing swap hysteresis penalty.
- **Standing-still hold**: If a slot has no valid detection in a frame, `DoublesSlotTracker` keeps it at its exact last `court_xy` and `bbox_xyxy` with zero velocity drift (`speed_mps = 0.0`, `is_occluded = True`) and **no slot expiry**, preserving lock through long stationary pauses or extended occlusions.

### 3.5 Offline Multi-Frame Refinement (`refine_player_tracks`)

```mermaid
flowchart LR
    RAW["Online FramePlayers + Crop Hists + depth_unreliable"] --> VDP["verify_and_fix_team_swaps (2-State Viterbi DP)"]
    VDP --> GAP["interpolate_player_gaps (<= 90 Frames Linear Bridge)"]
    GAP --> KIN["_kinematic_smooth_2d (Anisotropic Jacobian + IRLS Spline + 6.0 m/s Ceiling)"]
    KIN --> BOX["Hampel + Savgol(5) BBox Smooth + Central-Diff Speed"]
```

1. **Global Swap Repair (`verify_and_fix_team_swaps`)**: Marks ambiguity frames (either slot occluded/missing, `bbox IoU >= 0.05`, `court_dist < 0.9 m` with vertical foot gap `< 22 px`, or 1-frame jump `> 0.75 m`), groups clean runs (`>= 2` frames), and runs a 2-state Viterbi DP (`state 0 = normal`, `state 1 = swapped`) over global appearance evidence + endpoint physical continuity (`switch_penalty = 0.8`), propagating any state swaps into `depth_unreliable`. Transition gaps at state flips (`<= 90` frames) are flagged occluded for smooth bridging.
2. **Bidirectional Gap Interpolation (`interpolate_player_gaps`)**: Linearly interpolates `court_xy` and `bbox_xyxy` between real detections separated by `1..max_gap_frames` (`90`).
3. **Perspective-Calibrated IRLS Kinematic Smoother (`smooth_player_trajectories` / `_kinematic_smooth_2d`)**:
   - Computes per-frame anisotropic measurement sigmas `(sx, sy)` from finite-difference camera ray derivatives `(sigma_px * |dX/du|, sigma_px * |dY/dv|)` (`sx ∈ [0.035, 0.35] m`, `sy ∈ [0.045, 0.70] m`, with `sigma_px = 3.5`).
   - Downweights unreliable observations: interior `is_occluded` gaps (`0.0`, boundary holds `0.02`), `depth_unreliable` leg-occlusion frames (`qy *= 0.02`, `qx *= 0.7`), low-confidence frames (`conf < 0.55`), and rolling-median upward `y2` leg-cut spikes (`bh < 0.80 * med_h` and `y2 < med_y2 - 7 px`).
   - Solves a banded sparse MAP system minimizing weighted data residuals + acceleration energy `||D2 x||^2 / sigma_acc^2` (`sigma_acc = 6.5 m/s^2`) + occluded-edge tension `l_occ_tension` (`w_tension = 2.5^2 / sigma_acc^2` across edges touching `is_occluded` frames) across 6 IRLS iterations (3 Huber + 3 Cauchy). This flattens multi-frame Far-court depth yo-yos and prevents parabolic overshoot across long interior occlusion gaps while preserving genuine sprints with zero phase lag.
   - Applies an adaptive coupled 2D velocity ceiling (`max_speed_mps = 6.0 m/s`) via iterative gradient penalties so reconstructed human speeds cannot spike unrealistically.
   - Smooths `bbox_xyxy` via a `7`-frame Hampel (`18 px`) + `5`-frame `savgol_filter` pass, clamps court coordinates to runoff bounds, and recomputes `speed_mps` by 5-frame central differences (clamped to `max_speed_mps`, `0.0` for stationary holds).

---

## 4. Shuttlecock Tracking

### 4.1 TrackNetV3 ONNX with `native_16x9` Portrait Slicing (`src/goodminton/shuttle/tracker.py`)
`TrackNetV3OnnxTracker` runs `tracknet3_fp32.onnx` (`(1, 32, 288, 512)` input tensor) with `_select_onnx_providers` selecting `CUDAExecutionProvider` (calling `ort.preload_dlls()` when available on CUDA hosts) -> `CoreMLExecutionProvider` -> `CPUExecutionProvider`, gated by a finite-output `(1, 32, 288, 512)` dummy-tensor self-check (`ensure_ready()`):
- **32-Channel Tensor**: Channels `0..2` = median background RGB/255; channels `3..26` = `8` consecutive RGB/255 frames; channels `27..31` = zero padding.
- **Court-Guided Flight ROI (`_compute_active_roi`)**: Projects a 3D volume around the court (`X ∈ [-0.8, 6.9] m`, `Y ∈ [-0.5, 13.8] m`, height up to `7.5 m` for high clears).
- **`native_16x9` 3-Band Portrait Preprocessing (`_build_crop_bands`)**: Full-frame letterboxing shrinks `9:16` (`1080×1920`) video severely with wide black pillarboxes. Instead, `native_16x9` slices `rw × round(rw * 288 / 512)` (`1080×608` -> `0.474×` scale, zero padding) across `3` overlapping horizontal bands covering `8%..82%` of the active flight ROI height. Other supported modes: `two_band` and `letterbox`.
- **Heatmap Decoding, Motion Gating & Multi-Band Selection**: Applies sigmoid if outputs are raw logits, extracts up to `4` NMS-separated (`nms_radius=10`) peaks `>= conf_threshold` (`0.42`) via `_extract_heatmap_peaks` (`5×5` centroid), rejects stationary fixtures (`_patch_temporal_motion_p90 < 16.0` vs. `±2` frames inside the chunk), penalizes detections inside player lower-body/racket-handle/shoe regions (`-0.22`, rejecting `< 0.52` unless bridging an open-air trajectory), and locks onto smooth ballistic flights (`+0.25` within `75 px` after `>= 2` smooth frames, `-0.18` on `> 120 px` mid-flight teleports away from players).
- **Corridor-Guided Weak-Peak Rescue**: When an active smooth track (`>= 2` consecutive smooth frames) passes over a bright/white background (`_patch_bg_brightness_p75 >= 100.0`) and standard peaks drop out, Pass 2 relaxes thresholds (`rescue_conf_threshold = 0.18`, `rescue_min_temporal_motion = 5.0`) strictly inside a narrow `min(48, 22 + 6*dt)` px predicted corridor (`p + v*dt + 0.5*a*dt^2`, capped at `6` consecutive rescued frames, excluding player bodies), tagging recovered points with `corridor_rescued = True`.
- `MotionBlobShuttleTracker` serves as a lightweight background-subtraction + frame-diff fallback/testing backend (`--shuttle-backend motion`).

### 4.2 Trajectory Cleaning, Ballistic Smoothing & 3D Minimap Reconstruction (`postprocess.py`, `physics/shuttle_3d.py`)
`clean_shuttle_track` applies 7 sequential passes (also runnable offline via `goodminton render ... --reclean-shuttle`):
1. **Confidence Floor & Stale-Interpolation Strip**: Clears prior `interpolated` flags and detections below `min_conf` (`0.42`, preserving `corridor_rescued` detections).
2. **Local Static Suppression**: Drops detections staying within `4.5 px` for `>= 5` neighboring visible frames.
3. **Global Motionless-Pinpoint Hotspot Suppression**: Bins motionless detections (`min_step < 1.8 px`) across the entire match into `4 px` cells; any `3×3` cell cluster accumulating `>= 6` motionless hits is marked a permanent background hotspot (lights, wall pinholes, floor specks) and cleared whenever `min_step < 4.0 px` or `conf < 0.60`.
4. **Jump Spike & Player-Body Gates**: Drops single-frame spikes (`> 180 px/frame` out and back) and low-confidence detections (`< 0.58`) inside player body/racket-handle/shoe boxes unless smoothly bridged by open-air frames on both sides.
5. **Multi-Hypothesis Ballistic Tracklet Builder & Interval Claiming**: Groups observations using a 2nd-order kinematic predictor (`p + v*dt + 0.5*a*dt^2`, tight gate `<= 95 px`), filters weak/short/body-trapped tracklets, claims the full `[start_frame..end_frame]` window of top hypotheses so alternating ping-pong distractions cannot interleave inside an active smash, and splits at genuine hit reversals (`angle > 58°`).
6. **Within-Shot Quadratic Filtering, Savitzky-Golay Smoothing & Short-Gap Interpolation**: Rejects residual curve outliers (`> 22 px` vs. local `deg=2` fit), applies Savitzky-Golay (`window <= 7, poly=2`) strictly within each shot, and bridges `1..3`-frame internal gaps using local quadratic polynomials.
7. **Physics-Gated Cross-Tracklet Ballistic Gap Bridging (`_bridge_ballistic_shot_gaps`)**: Bridges medium dropouts (`1..18` frames, e.g., shuttle crossings over bright/white backgrounds) between consecutive shots using endpoint-pinned cubic (or quadratic fallback) fits whenever joint residual RMS (`<= 9.5–11.0 px`), velocity-chord consistency, downward gravity curvature (`a_y ∈ [-1.2, 10.0]`), no horizontal velocity flip/surge, and no acoustic hit / player-reach direction bend veto indicate a continuous free flight. Filled points are marked `interpolated = True` and rendered seamlessly with the active shuttle trail.

`reconstruct_shuttle_3d_track` (`src/goodminton/physics/shuttle_3d.py`) solves court `court_xy` and height `height_m` across every shot so the minimap shuttle accurately crosses the net:
- **Multi-Scale Hit Segmentation & Clear Merging (`segment_shuttle_shots`)**: Splits contiguous flights on gravity-violating falling-to-rising rebounds (`+y` apex rebounds), multi-scale direction bends (`> 55°`, preserving smooth ballistic apexes), and smash/drive speed jumps, while bridging `4..14`-frame high-clear apex gaps (`_merge_ballistic_fragments`) when polynomial curvature matches free-fall flight.
- **Per-Side Anchors & 4-Hypothesis Cross-Net RK4 (`_find_side_anchor`, `_fit_shot_hypothesis`)**: Evaluates separate candidate anchors on the `near` and `far` halves (scoring 3D cylinder proximity + scale-normalized expanded 2D bounding-box proximity so near players standing along a camera ray cannot hijack far-court shots). Fits 3D RK4 aerodynamic drag trajectories (`v_terminal=6.7 m/s`, `least_squares` with `soft_l1`, with Ray-Y depth fallback for `2..4`-frame shots and hidden-hit splitting above `24 px` RMS) across `(near->far, far->near, near->near, far->far)`, penalizing same-side flights (`+22`), low net clearances (`Y = 6.70 m`), and implausible launch speeds.
- **Rally-Level Viterbi Decoding & Plane Fallback**: Runs dynamic programming across consecutive shots in a rally (`gap <= 5` frames penalizes endpoint side mismatches by `+25`, `6..18` frames by `+8`) to enforce physically consistent `Near <-> Far <-> Near` alternation, falling back to bounded `Z = 1.8 m` plane intersection only when no valid 3D hypothesis exists.

---

## 5. Hit Detection, 3D Speed, Rally FSM & Scoring

> **Note**: This stage is **disabled by default** (`enable_scoring = False` / `--disable-scoring`) because automatic rally endpoint attribution is still experimental. When disabled, `run_analysis` skips 48 kHz audio extraction, `detect_hits`, `segment_rallies`, and `score_rallies` (leaving `rallies=[]`, `points=[]`, `rally_count=0`) and hides the top score HUD banner during rendering. Pass `--enable-scoring` to turn all of Section 5 and the HUD back on.

- **Acoustic Onset Detection (`src/goodminton/video/audio.py`)**: Extracts `48 kHz` mono PCM via `ffmpeg`, applies a 4th-order `1.5–8 kHz` Butterworth bandpass (`sosfiltfilt`), computes `15 ms`-window RMS (`5 ms` hop) + positive flux (`0.5 * rms + 1.5 * diff`), and detects peaks above a `0.6 s` local median + MAD SNR floor (`min_gap_s=0.22`, `prominence_sigma=2.5`) with a global noise floor and `15 ms` edge guard.
- **Audio-Visual Hit Fusion (`src/goodminton/physics/hits.py`)**: `detect_hits` identifies shuttle velocity inflections (`angle > 34°` or `vy` reversal `> 140 px/s`), matches nearest players (weighting visible wrists by `0.85×`), fuses audio onsets within `±0.14 s` (`+0.35` confidence boost or player-nearby audio recovery within `140 px` and `±2` frames), deduplicates within `0.25 s`, keeps audio-matched or high-confidence (`>= 0.62`) hits, and estimates `hit_pos_3d` by blending shuttle ray height (`65%`) with wrist height (`35%`).
- **3D Aerodynamic Speed Solver (`src/goodminton/physics/speed_3d.py`)**: Fits `[x0, y0, z0, vx0, vy0, vz0]` of an RK4 quadratic aerodynamic drag trajectory (`a = [0, 0, -9.81] - (g / v_terminal^2) * |v| * v`, `v_terminal=6.7 m/s`) against observed shuttle `(u, v)` pixels and soft 3D start/end priors via `scipy.optimize.least_squares` (`soft_l1`, `tier2_drag3d`). Falls back to chord distance over shot duration (`tier1_avg`) if fewer than `4` observations exist or reprojection RMS `>= 60 px`.
- **Rally FSM & BWF Scoring (`src/goodminton/analytics/rally_fsm.py`, `src/goodminton/analytics/scoring.py`)**:
  - `segment_rallies` groups hits into rallies (`gap_end_s = 2.2 s`, extending up to `1.45 * gap_end_s` when shuttle visibility `>= 45%`), requiring `>= 2` hits or duration `>= 1.2 s`.
  - `score_rallies` classifies endpoints (`net_fault`, `in_bounds`, `out_of_bounds`) from landing XY, cross-checks against Rally `N+1`'s `serving_side` under BWF rally-point rules (point winner serves next), and flags disagreements with `needs_review = True`.

---

## 6. Annotated Rendering & CLI Progress Logging

- **Subtle Court & Player Overlays (`src/goodminton/calibration/geometry.py`, `src/goodminton/viz/renderer.py`)**:
  - `draw_court_overlay` pre-samples static court/net polylines once before encoding and blends `1 px` court and net lines onto the frame at `court_overlay_alpha = 0.18` (override with `--court-alpha 0.0..1.0`; `0.0` hides overlay lines cleanly).
  - Player outer bounding boxes (`1 px` solid or dashed when `is_occluded`) are drawn onto an overlay layer blended at `32%` opacity so the match stays clearly visible, while compact outlined labels (`fontScale=0.48`) are drawn cleanly on top.
- **Custom Player Names & Named Minimap**:
  - `player_names` maps internal slots to display names (defaults: `Near-1 -> Long`, `Near-2 -> Tung`, `Far-1 -> Vu`, `Far-2 -> Tien`; configurable via `--near1`, `--near2`, `--far1`, `--far2`) and is stored on `MatchAnalysis.player_names`.
  - Use `goodminton render <video> <match_analysis.json>` (plus `--reclean-shuttle` to re-run ballistic shuttle cleaning & 3D minimap reconstruction) to re-render `annotated.mp4` and `heatmap.png` with updated labels or `--court-alpha` without re-running tracking.
  - `_draw_minimap` softly clamps player dots within `[x0 - 4, x0 + map_w + 4]` and `[y0 - 4, y0 + map_h + 4]`, places shadowed display names next to each dot using collision avoidance (`below / above / right / left`) clamped inside the minimap bounds, and optionally draws the reconstructed 3D shuttlecock (`show_minimap_shuttle`, disabled by default — opt in via `--minimap-shuttle`) as a bright yellow dot with a height halo ring (`4..11 px` proportional to `height_m`) and fading trail (resetting on `> 2`-frame gaps or `> 3.5 m` discontinuities). When `enable_scoring=False`, the top score HUD is omitted and the minimap sits at `top_y = 24`.
- **Live Flushed Progress Logging (`src/goodminton/pipeline.py`, `src/goodminton/viz/renderer.py`)**:
  - Prints flushed (`flush=True`) stage banners (`[1/6]` probe, `[2/6]` median background, `[3/6]` calibration, `[Audio]` skipped/active, `[4/6]` tracking including `device`, `pose`, `fp16`, `tracknet` provider, and `batch`, `[5/6]` refinement, `[6/6]` export) plus `[Track]` and `[Render]` progress every ~5 seconds with frame count, percentage, processing `fps`, elapsed time, and ETA.
- **Hardware Video Encoding (`_select_video_encoder_args`)**: Selects `h264_videotoolbox` on macOS, probes `h264_nvenc` via a 1-frame runtime test (`_nvenc_is_usable()`) on CUDA hosts, and falls back to multi-threaded `libx264` (`--encoder auto|videotoolbox|nvenc|libx264`). See [COLAB.md](COLAB.md) for the Google Colab GPU workflow.
- **Court Movement Heatmap (`src/goodminton/viz/heatmap.py`)**: Automatically renders a 5-panel calibrated BWF court density dashboard (`All Players` + `Near-1`, `Near-2`, `Far-1`, `Far-2`) as `heatmap.png` during `goodminton analyze` (`--heatmap/--no-heatmap`), showing movement distance, avg/max speeds, average base centroid, and a `TURBO` density colorbar (downweighting `is_occluded` holds `0.25×` and applying Gaussian KDE `sigma_m = 0.42 m`). By default (`--playtime-heatmap` / `--playtime-only`), density and distance/speed stats are computed **only over active playtime** (without bridging idle gaps across rallies); pass `--full-heatmap` or `--all-frames` to include idle frames. Can also be generated standalone from any saved `match_analysis.json` via `goodminton heatmap <match_analysis.json> [--split] [--sigma-m ...] [--recompute-playtime]`.

---

## 6b. Active Playtime Tracking & Idle Trimming (`src/goodminton/analytics/playtime.py`)

Independent of experimental scoring (`--enable-scoring`), `detect_playtime` separates active rallies from idle breaks (serve preparation, shuttle retrieval, between-point rest) so heatmaps, movement stats, annotated HUD badges, and trimmed exports reflect real playtime:

1. **FPS-Agnostic Multimodal Scoring (`0.2 s` bins)**:
   - **Tier 1 (`tier1_full`)**: Fuses TrackNetV3 shuttle visibility (with idle toss-back damping), 48 kHz acoustic hit rate + floor-anchored `1.5–8 kHz` transient flux, and player burst kinematics (`speed > 1.5 m/s` + opposing-team acceleration).
   - **Tier 2 (`tier2_audio_player` / `tier2_shuttle_player`)**: Automatically activates for fast `--sample-fps 5 --shuttle-backend none` runs (fusing 48 kHz audio + interpolated player kinematics) or silent shuttle-only videos.
   - **Tier 3 (`tier3_player_only`)**: Fallback using player speed/acceleration bursts alone.
2. **2-State Viterbi Core + Physics-Aware Boundary Snapping**:
   - Decodes `IDLE <-> PLAY` transitions with hysteresis and merges tiny `< 1.8 s` mid-rally gaps.
   - Snaps rally starts backward to first shuttle launch / serve audio / pre-serve speed trough, snaps rally ends forward to last valid flight/hit while pruning post-point shuttle pass-backs, and filters stray noise/toss-back blips.
3. **Outputs & CLI**:
   - Persists `playtime_segments`, `total_playtime_s`, `total_idle_s`, `playtime_ratio`, `playtime_method` in `match_analysis.json` and exports `playtime.csv`.
   - Draws a live `IN PLAY` / `IDLE` pill with cumulative playtime (`Play mm:ss / mm:ss`) in `annotated.mp4` (`--show-playtime-hud/--hide-playtime-hud`).
   - Run `goodminton heatmap <json> --recompute-playtime` or `goodminton render <video> <json> --recompute-playtime` to compute playtime offline on existing analyses without re-running YOLO/TrackNet.
   - Run `goodminton trim-idle <video> <json> [-o out.mp4]` (or `goodminton analyze ... --export-playtime`) to render an upright H.264/AAC MP4 containing only active playtime.

---

## 7. Key Configuration Defaults (`src/goodminton/core/config.py`)

| Subsystem | Parameter | Default | Role |
| :--- | :--- | :--- | :--- |
| Video Reader | `sample_fps` | `25.0` (`--sample-fps`) | Target analysis frame rate cap via `ffmpeg -vf fps=...` (keeps native fps automatically when source `<= 25 fps`; pass `--sample-fps 0` for native source fps, or `--sample-fps 10` for fast heatmaps/playtime; see [FPS_BENCHMARK.md](FPS_BENCHMARK.md)) |
| Player Detector | `yolo_det_model` / `yolo_model` | `yolo11m.pt` / `yolo11s-pose.pt` | Two-scale boxes + optional COCO keypoints |
| Player Detector | `enable_pose` | `True` (`--pose`) | Runs `yolo11s-pose` for occluded hip depth & wrists (`--no-pose` disables) |
| Video Rendering | `show_minimap_shuttle` | `False` (`--no-minimap-shuttle`) | Hides experimental 3D shuttlecock dot on minimap unless `--minimap-shuttle` |
| Player Detector | `player_imgsz` / `player_far_imgsz` | `960` / `960` | Resolution for court & zoomed far crops |
| Player Detector | `player_conf` / `player_batch_size` | `0.14` / `16` | Person recall threshold & batch size (`--batch-size`) |
| Slot Tracker | `player_names` | `Long / Tung / Vu / Tien` | Display names for `Near-1/2`, `Far-1/2` |
| Slot Tracker | `court_runoff_x_m` / `court_runoff_y_m` | `1.4` / `2.0` | On-court inclusion margin beyond lines (m) |
| Slot Tracker | `player_max_occlusion_frames` | `90` | Max gap (frames) for offline interpolation |
| Slot Tracker | `player_max_speed_mps` | `6.0` | Human velocity ceiling in kinematic smoother |
| Slot Tracker | `player_kinematic_sigma_px` / `player_kinematic_sigma_acc` | `3.5` / `6.5` | Pixel uncertainty (px) & accel prior (`m/s^2`) |
| Slot Tracker | `player_hampel_window` / `player_smooth_window` | `7` / `9` | BBox despiking & config smoothing window |
| Shuttle Tracker | `tracknet_preprocess` | `native_16x9` | Portrait-safe 3-band crop mode |
| Shuttle Tracker | `tracknet_conf_threshold` | `0.42` | Heatmap peak confidence threshold |
| Shuttle Tracker | `rescue_conf_threshold` / `rescue_min_temporal_motion` | `0.18` / `5.0` | Corridor-guided weak-peak rescue thresholds over bright backgrounds (`>= 100` gray, `<= 6` consecutive frames) |
| Shuttle Postprocess | `bridge_max_gap` | `18` | Max cross-tracklet dropout (frames) bridged by physics-gated cubic/quadratic fit |
| Physics & FSM | `enable_scoring` | `False` | Enable audio hits, rallies & score HUD (`--enable-scoring`) |
| Physics & FSM | `shuttle_terminal_velocity_mps` | `6.7` | Badminton shuttle aerodynamic terminal speed |
| Physics & FSM | `rally_gap_end_s` / `rally_min_hits` | `2.2` / `2` | Inter-hit timeout & minimum rally size |
| Rendering | `video_encoder` | `auto` | Prefers `h264_videotoolbox` / verified `h264_nvenc`, fallback `libx264` |
| Rendering | `court_overlay_alpha` | `0.18` | Court & net wireframe opacity (`--court-alpha`) |
| Rendering | `generate_heatmap` | `True` | Export 5-panel `heatmap.png` (`--heatmap/--no-heatmap`) |
