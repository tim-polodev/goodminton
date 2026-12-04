# Goodminton — AI Badminton Video Analysis Plan

## 1. Ground-Truth Findings from Your Sample Video & Environment

Inspection of [sample_videos/game1.mp4](sample_videos/game1.mp4) and the local environment established the following constraints and baseline specs:

- **Video specs**: DJI Osmo Nano, `1080×1920` **vertical (9:16)** portrait (stored as `1920×1080` HEVC 10-bit with `-90°` display-matrix rotation), `29.97 fps`, `7m 28s` (`13,436` frames), `48 kHz` stereo audio.
- **Scene geometry**:
  - **Stationary rear-court camera** mounted ~1.5–2 m high behind the near baseline (does not pan/zoom).
  - **Noticeable wide-angle barrel distortion** (curved near baseline and roof trusses).
  - **Near outer court corners are slightly cropped** at the bottom-left/right edges, while interior BWF court line intersections and both net posts (`Z = 1.55 m`) are clearly visible.
  - **Doubles match** (2 near players in black, 2 far players in red) with **off-court spectators** visible on the left bench.
  - **Shuttle background**: high clears fly across a grey corrugated roof and bright side LED strips.
- **Local hardware**: Apple M2 Pro (32 GB unified memory), `ffmpeg`/`ffprobe`, Python 3.13, `uv` — sufficient for local PyTorch MPS / ONNX inference without needing a cloud GPU for MVP inference.

---

## 2. System Architecture

```text
Video (MP4) ──┬──► [0] Rotation-safe 8-bit Decoder + 48 kHz Audio Extraction
              │
              ├──► [1] Court Calibration & Undistortion (once per static video)
              │        • Interior BWF keypoints + net posts → K, dist, R, t (solvePnP)
              │        • Outputs: ground homography H + full 3D projection P
              │
              ├──► [2] On-Court Player Detection, Pose & Tracking
              │        • YOLO11-pose + BoT-SORT/ByteTrack
              │        • Foot keypoints projected to court coords → filter to court polygon
              │        • Persistent IDs + Near/Far team assignment
              │
              ├──► [3] Shuttlecock Tracking
              │        • Multi-frame heatmap tracker (TrackNetV3 / WASB)
              │        • Aspect-preserving crop/pad for 9:16 portrait + trajectory denoising
              │
              ├──► [4] Audio-Visual Hit Detection & 3D Shuttle Speed
              │        • Audio racket-"pop" onsets + trajectory inflections + wrist proximity
              │        • Physics-based 3D aerodynamic drag fit to camera rays → speed (km/h)
              │
              ├──► [5] Rally Segmentation & Point/Score Engine
              │        • Rally FSM (shuttle flight + audio hits + player movement)
              │        • Endpoint classifier (in / out / net) + Next-Server self-correction
              │
              └──► [6] Outputs
                       • Annotated MP4 (overlays + 2D top-down mini-map + live speed & score)
                       • match_analysis.json & CSV (rallies, shots, speeds, positions, scores)
                       • Optional lightweight review UI for calibration & low-confidence points
```

---

## 3. Technical Design by Feature

### A. Court Calibration & Lens Undistortion
- **Why**: Accurate player filtering, in/out line calls, and 3D shuttle speed all depend on metric court coordinates (standard BWF doubles court: `6.10 m × 13.40 m`, net height `1.55 m` at posts / `1.524 m` at center).
- **Approach**:
  - Do **not** assume all 4 outer corners are visible (they are cropped in `game1.mp4`). Instead, define a canonical map of all 22 BWF floor intersections plus the 2 net-post tops.
  - Phase 1: Lightweight interactive calibration tool (click 8–12 visible intersections + net-post tops once per fixed camera video, saved to `calibration.json`) to solve camera intrinsics, radial distortion (`k1, k2`), and extrinsics (`R, t`) via `cv2.calibrateCamera` / `cv2.solvePnP`.
  - Optional Phase 2 upgrade: Auto-detect white court lines via segmentation/Hough lines and refine with the known BWF template.

### B. Detecting Players on the Field
- **Model**: `YOLO11m-pose` (or `YOLOv8m-pose`) running on Apple MPS/CoreML, paired with **BoT-SORT / ByteTrack** for multi-object tracking.
- **On-court filtering**:
  - Use the midpoint of each detected person's **left/right ankle keypoints** (fallback: bottom-center of bounding box) projected onto the undistorted ground plane via `H`.
  - Keep only tracks whose ground position falls inside the court polygon + a configurable court-runoff margin (e.g., `1.0–1.5 m`), eliminating seated spectators on the left.
  - Enforce at most 2 active players per side (`Y < 6.7 m` = Near team, `Y > 6.7 m` = Far team; handles singles or doubles automatically).
- **Bonus from pose**: Wrist/shoulder keypoints directly support hit-height estimation (`Z_hit`) and serve-motion detection.

### C. Shuttlecock Detection & Tracking
- **Why standard object detectors struggle**: At `29.97 fps`, a 250 km/h smash travels **~2.3 m per frame**, creating a faint streak rather than a crisp shuttlecock.
- **Model**: Use a **multi-frame temporal heatmap model** — **TrackNetV3** (8-frame input + trajectory inpainting module) or **WASB** — which exploits temporal motion context across consecutive frames.
- **Portrait 9:16 handling (critical)**: Pretrained TrackNet weights expect `512×288` (16:9). Directly squishing `1080×1920` ruins small-object aspect ratio. Instead:
  - Crop to the active court + overhead flight corridor (excluding dead floor below the near baseline and irrelevant side margins), then use **aspect-preserving letterboxing or overlapping tiles** before mapping detections back to original coordinates.
- **Post-processing**: Median/Kalman outlier rejection to kill false positives on ceiling trusses/LED lights, plus short-gap spline interpolation.
- **Fine-tuning contingency**: Benchmark pretrained weights on a 60s clip of `game1.mp4` first. If recall is `< 80%` (common with metal roofs/low rear angles), fine-tune on ~250–400 labeled frames from your venue.

### D. Shuttle Speed Estimation (3D Physics-Based)
- **Key pitfall**: Projecting an airborne shuttle's 2D pixel `(u, v)` onto the floor plane (`Z = 0`) produces huge errors from a low rear camera because vertical height `Z` looks identical to depth `Y`.
- **Two-tier estimation**:
  1. **Hit timestamp fusion**: Combine (a) 2D shuttle velocity/angle reversals, (b) shuttle proximity to a player's wrist/racket pose, and (c) **48 kHz audio onset spikes** (sharp racket-impact transients). Audio is especially valuable at 30 fps because it localizes impact to `< 10 ms`.
  2. **Speed calculation per shot**:
     - **Tier 1 (robust baseline — average flight speed)**: Distance between hitter's 3D hit location `(X_h, Y_h, Z_h)` and receiver/landing 3D location over `Δt`.
     - **Tier 2 (true launch/peak speed via aerodynamic drag fit)**: Badminton shuttles follow the quadratic drag ODE $\frac{d\mathbf{v}}{dt} = \mathbf{g} - \frac{g}{v_T^2}\|\mathbf{v}\|\mathbf{v}$ ($v_T \approx 6.7\text{ m/s}$). Given the calibrated camera matrix `P = K[R|t]`, optimize initial 3D state $(\mathbf{p}_0, \mathbf{v}_0)$ to minimize 2D reprojection error against observed shuttle pixels between two hits, constrained by the hitter's court `(X, Y)` and pose height `Z_hit`. Report both **initial launch speed (km/h)** and **average speed (km/h)** along with fit residual (confidence).

### E. Rally Count
- **Finite-State Machine (`IDLE` → `SERVE` → `IN_RALLY` → `RALLY_END`)** driven by three fused signals:
  1. **Shuttle activity**: sustained parabolic/drag flight crossing the net (`Y = 6.7 m`).
  2. **Audio hit cadence**: rhythmic racket impacts spaced `0.3–2.5 s` apart.
  3. **Player activity**: players in court bounds with elevated footwork speed vs post-rally walking/shuttle pickup.
- **Post-filtering**: Discard false micro-rallies (`< 1.5 s` or `< 2` hits unless confirmed serve + immediate fault), outputting `[start_s, end_s]`, duration, shot count, and running rally count.

### F. Point Attribution & Scoreboard
Point attribution is the hardest vision problem from a single low rear camera (especially far-baseline in/out calls). Use a **two-signal strategy**:
1. **End-of-rally physical outcome**:
   - Track the last valid hitter (`Near` or `Far`).
   - Classify termination:
     - **Net fault**: shuttle stops/reverses near `Y ≈ 6.7 m` and drops on hitter's side → opponent scores.
     - **In-bounds floor landing**: 3D fitted trajectory reaches `Z ≈ 0` inside doubles boundaries (`[0, 6.10] × [0, 13.40]`) → hitter scores.
     - **Out-of-bounds**: trajectory lands outside boundaries → opponent scores.
2. **Next-Server Cross-Check (high-leverage badminton rule)**:
   - Under BWF rally-point scoring, **the side that wins Rally `N` always serves Rally `N+1`**.
   - Detecting which side initiates the serve of Rally `N+1` (player standing inside the service box + shuttle originating from that side + first audio hit) provides a strong independent signal that corrects noisy far-baseline landing calls.
   - When visual outcome and next-server disagree (or for the final rally of the video), flag the point with `needs_review: true` and its confidence score.

---

## 4. Phased Implementation Roadmap

Each phase is built and verified on a **60-second test clip** extracted from `game1.mp4` before running on the full 7.5-minute video.

| Phase | Milestone | Verification Criteria |
|---|---|---|
| **1** | **Project scaffold, video I/O & court calibration** | Rotation-safe HEVC decoder works; calibration tool saves `calibration.json`; reprojected 3D court lines & net wireframe align within `< 5 px` across `game1.mp4`. |
| **2** | **On-court player detection, pose & tracking** | Detects all 4 players consistently; `0` spectators kept on-court; accurate Near/Far IDs rendered on a 2D top-down mini-map. |
| **3** | **Shuttlecock tracking** | Pretrained TrackNetV3/WASB benchmarked on a 60s clip (precision/recall measured); aspect-safe preprocessing tuned; fine-tuning script ready if recall `< 80%`. |
| **4** | **Audio-visual hit detection & 3D shuttle speed** | Hit timestamps align with visible racket contacts; 3D drag-fit speeds produce physically plausible ranges (e.g., clears ~120–200 km/h, smashes ~180–320 km/h, drops ~40–90 km/h) with low reprojection error. |
| **5** | **Rally counter & point/score engine** | Hand-label 10 consecutive rallies in `game1.mp4` as ground truth; verify rally count, rally timestamps (±1s), and point attribution accuracy (with next-server cross-check). |
| **6** | **Full-match CLI, annotated video & JSON/CSV export** | Single CLI command runs end-to-end on full `game1.mp4`, outputs annotated MP4 + structured stats + optional lightweight review UI. |

---

## 5. Proposed Repository Layout

```text
goodminton/
├── pyproject.toml                  # uv-managed Python dependencies
├── sample_videos/
│   └── game1.mp4
├── src/goodminton/
│   ├── video/
│   │   ├── reader.py               # Rotation-aware ffmpeg/OpenCV frame reader
│   │   └── audio.py                # 48 kHz audio extraction + racket-hit onset detector
│   ├── calibration/
│   │   ├── court_model.py          # Canonical BWF 3D court & net geometry
│   │   ├── calibrator.py           # Interactive keypoint picker + solvePnP + undistortion
│   │   └── geometry.py             # Pixel <-> 2D court <-> 3D ray transforms
│   ├── players/
│   │   ├── detector.py             # YOLO-pose + BoT-SORT/ByteTrack
│   │   └── court_filter.py         # Court-polygon filter + Near/Far team assignment
│   ├── shuttle/
│   │   ├── tracker.py              # TrackNetV3 / WASB inference (9:16-safe preprocessing)
│   │   └── postprocess.py          # Outlier removal + trajectory smoothing
│   ├── physics/
│   │   ├── hits.py                 # Audio + trajectory + pose hit detection
│   │   └── speed_3d.py             # Aerodynamic drag 3D trajectory solver
│   ├── analytics/
│   │   ├── rally_fsm.py            # Rally segmentation & rally counter
│   │   └── scoring.py              # Endpoint classifier + next-server score engine
│   ├── viz/
│   │   ├── renderer.py             # Annotated MP4 renderer + 2D mini-map HUD
│   │   └── export.py               # JSON / CSV match report exporter
│   └── cli.py                      # End-to-end CLI entrypoint
├── scripts/                        # Clip extraction & ground-truth evaluation scripts
└── tests/                          # Unit tests (geometry, physics solver, FSM, scoring)
```

---

## 6. Open Decisions / Key Questions

Before kicking off Phase 1, confirm preferences on these design choices:

1. **Scope of output**: Start with a **CLI + annotated MP4 + JSON/CSV report**, or also include a **local web UI** (e.g., Streamlit/FastAPI + React) for clicking court calibration points and reviewing rallies/scores? - Answer: Can create a local web UI for calibration
2. **Court calibration workflow**: Is a quick **1-minute manual click calibration** (once per fixed camera angle, saved and reused for all videos from the same tripod spot) acceptable for v1, or is fully automatic court detection required from day 1? - Answer, Automatic court detection would be nice
3. **Match types**: Should v1 support **both doubles and singles** (automatic via court-polygon player count), or doubles-only? - Support double for now
4. **Compute preference**: Keep everything **100% local on the Apple M2 Pro** (no paid APIs), or allow an optional cloud GPU / multimodal VLM (e.g., Gemini video understanding) as an auxiliary signal for ambiguous point/score calls?- For now keep everything on local, but I'll also use services on google cloud or AWS in the future, so make them flexible.
