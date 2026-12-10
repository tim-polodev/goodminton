# Framerate Reduction Benchmark (`--sample-fps`)

Empirical benchmark measuring runtime speedup vs. analytical deviations when subsampling a **50 fps** DJI match recording (`1920×1080`) down to `30`, `25`, `24`, `15`, and `10` fps before tracking.

---

## TL;DR — Recommended Sweet Spots (50 fps Source)

| Goal | Recommended Setting | Speedup | Analytical Fidelity vs. 50 fps |
| :--- | :--- | :--- | :--- |
| **Full analytics** (players, shuttlecock, playtime, optional speed/scoring) | `--sample-fps 25` *(built-in default)* | **~1.84×–1.96×** | **1.49 px** median shuttle 2D error, **1.0000** playtime IoU (`0.00s` delta), **0.001 m** median player XY error, **r = 0.9997** heatmap correlation *(automatically skipped when source `<= 25 fps`)* |
| **Fast heatmaps & idle trimming only** (player movement + playtime) | `--sample-fps 10` | **~3.77×–4.78×** | **r = 0.9995** heatmap correlation, **0.9921** playtime F1 (`-1.10%` playtime), **2.1 cm** median player XY error *(not recommended for shuttle 3D/speed)* |
| **Pre-transcoding beforehand?** | **Not needed** | Slower overall | Built-in `--sample-fps` streams via `ffmpeg -vf fps=...` in `VideoReader` without extra disk I/O or re-encoding loss, and keeps `pipeline.py` frame-window scaling active |

---

## 1. Test Setup

- **Source Video**: `sample_videos/DJI_20261205083420_0066_D.MP4` (`1920×1080` @ `50.0 fps`, `13m01s` / `780.68s`, `39,034` frames)
- **Calibration**: `outputs/calibrations/DJI_20261205083420_0066_D.json` (`RMS = 2.10 px`)
- **Evaluation Window**: `388s–433s` (`45s`, spanning 2 complete rallies and 3 idle intervals)
- **Hardware & Runtime Config**: Apple M2 Pro (`32 GB` RAM), `device=mps` (`yolo11m.pt` + `yolo11s-pose.pt`, `batch_size=16`, FP32), `CoreMLExecutionProvider` (`TrackNetV3OnnxTracker`), `playtime=True`, `heatmap=True`, `enable_scoring=False`, `render_video=False`
- **Offline Hit / Speed Check**: `detect_hits` + `segment_rallies` were also run offline on each saved `MatchAnalysis` (`shuttle_track`, `frame_players`, `calibration`, `audio_hits`) to quantify hit and 3D shuttle speed drift.
- **Pre-transcoded 25 fps Check (`pre_25`)**: Sliced and transcoded with `ffmpeg -ss 388 -t 45 -vf fps=25 -c:v h264_videotoolbox -b:v 15M -c:a copy` (`1920×1080`, `25.0 fps`, `rotation=0`), then analyzed without `--sample-fps`.

---

## 2. Measured Benchmark Results

### 2.1 Speedup & Runtime

Tracking throughput (`YoloPosePlayerDetector` + `TrackNetV3OnnxTracker`) stayed nearly constant at **9.8–10.3 fps** across all runs, so total runtime scales linearly with the sampled frame count.

| Run | Eff. FPS | Frames | Track (s) | Total (s) | Track Speedup | Total Speedup | Proj. 13m01s Match (M2 Pro) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fps_50` (baseline) | 50 | 2,250 | 220.0 | 241.6 | 1.00× | 1.00× | 64.0m |
| `fps_30` | 30 | 1,350 | 134.0 | 153.3 | 1.64× | 1.58× | 39.1m |
| **`fps_25`** | **25** | **1,125** | **112.0** | **131.0** | **1.96×** | **1.84×** | **32.7m** |
| `fps_24` | 24 | 1,080 | 106.0 | 125.8 | 2.08× | 1.92× | 31.0m |
| `fps_15` | 15 | 675 | 68.0 | 87.2 | 3.24× | 2.77× | 20.0m |
| `fps_10` | 10 | 450 | 46.0 | 64.1 | 4.78× | 3.77× | 13.6m |
| `pre_25` (pre-transcoded) | 25 | 1,125 | 109.0 | 121.0 | 2.02× | 2.00× | 31.7m *(35.6m w/ 13.3s transcode)* |

### 2.2 Player Tracking, Movement Stats & Heatmap Deviations

Candidate trajectories were aligned by `timestamp_s` against interpolated 50 fps trajectories; movement distances and 400×800 KDE density maps (`sigma_m = 0.42 m`) were computed over active playtime using `goodminton.viz.heatmap`.

| Run | Label Flips | Frame Swap% | XY Err Med / P95 (m) | Occ% | Total Dist (m, Δ%) | Avg / Max Spd (m/s) | Heatmap All `r` / Cos | Slots Mean `r` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fps_50` | none | 0.00% | 0.000 / 0.000 | 3.0% | 69.9 (+0.00%) | 0.68 (+0.0%) / 3.08 | 1.0000 / 1.0000 | 1.0000 |
| `fps_30` | none | 0.00% | 0.003 / 0.026 | 3.2% | 69.2 (-0.98%) | 0.67 (-1.7%) / 3.01 | 0.9999 / 0.9999 | 0.9997 |
| **`fps_25`** | **none** | **0.00%** | **0.001 / 0.031** | **3.3%** | **67.8 (-3.09%)** | **0.65 (-3.9%) / 3.09** | **0.9997 / 0.9998** | **0.9995** |
| `fps_24` | none | 0.00% | 0.005 / 0.030 | 3.3% | 67.5 (-3.44%) | 0.65 (-4.9%) / 3.04 | 0.9996 / 0.9997 | 0.9993 |
| `fps_15` | none | 0.00% | 0.010 / 0.063 | 3.5% | 67.1 (-4.00%) | 0.64 (-6.4%) / 3.03 | 0.9996 / 0.9997 | 0.9992 |
| `fps_10` | none | 0.00% | 0.021 / 0.089 | 3.5% | 66.9 (-4.31%) | 0.62 (-9.1%) / 2.80 | 0.9995 / 0.9996 | 0.9985 |
| `pre_25` | far | 0.00% | 0.003 / 0.050 | 3.9% | 67.3 (-3.71%) | 0.65 (-4.5%) / 3.07 | 0.9995 / 0.9996 | 0.9986 |

### 2.3 Shuttlecock Tracking, Active Playtime & Offline Hit/Speed Deviations

Shuttle 2D/3D errors were measured at candidate visible frames bracketed by visible 50 fps points within `<= 0.05 s`. Playtime IoU/F1 was evaluated on a 20 Hz (`0.05 s`) binary mask grid over the 45 s clip.

| Run | Shuttle Vis% | Interp% (Total) | 2D Err Med / P95 (px) | 3D Cov% | 3D XY Err Med / P95 (m) | Height Err Med / P95 (m) | Playtime IoU / F1 | Playtime Δ | Offline Hits | Peak / Avg Speed (km/h, Δ%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fps_50` | 40.0% | 5.8% | 0.00 / 0.00 | 93.8% | 0.000 / 0.000 | 0.000 / 0.000 | 1.0000 / 1.0000 | +0.00s (+0.00%) | 23 | 143.8 / 29.6 |
| `fps_30` | 42.6% | 3.2% | 2.84 / 11.68 | 100.0% | 0.277 / 5.422 | 0.041 / 0.652 | 0.9942 / 0.9971 | +0.09s (+0.34%) | 26 | 180.7 (+25.7%) / 31.3 (+5.7%) |
| **`fps_25`** | **43.2%** | **2.2%** | **1.49 / 11.31** | **99.6%** | **0.320 / 5.623** | **0.043 / 0.720** | **1.0000 / 1.0000** | **+0.00s (+0.00%)** | **28** | **165.0 (+14.7%) / 31.4 (+6.1%)** |
| `fps_24` | 43.3% | 3.0% | 3.85 / 15.95 | 100.0% | 0.698 / 6.986 | 0.085 / 0.907 | 0.9903 / 0.9951 | +0.21s (+0.83%) | 28 | 201.1 (+39.9%) / 31.8 (+7.4%) |
| `fps_15` | 41.8% | 1.3% | 6.23 / 16.49 | 100.0% | 1.050 / 7.335 | 0.147 / 0.891 | 0.9961 / 0.9980 | -0.01s (-0.05%) | 27 | 229.8 (+59.8%) / 34.7 (+17.2%) |
| `fps_10` | 38.0% | 1.1% | 10.52 / 26.69 | 99.4% | 1.346 / 8.214 | 0.156 / 0.756 | 0.9844 / 0.9921 | -0.28s (-1.10%) | 29 | 195.4 (+35.9%) / 39.0 (+31.8%) |
| `pre_25` | 43.4% | 2.4% | 1.49 / 11.35 | 99.6% | 0.352 / 6.227 | 0.046 / 0.679 | 1.0000 / 1.0000 | +0.00s (+0.00%) | 28 | 164.2 (+14.2%) / 31.8 (+7.4%) |

---

## 3. Key Technical Takeaways

1. **Exact Integer Divisors Beat Fractional Resampling (`25 fps` vs. `30` / `24 fps`)**
   - `50 / 25 = 2` samples every second native frame at an exact, uniform `40 ms` spacing (`dt`).
   - By contrast, resampling `50 -> 30 fps` (`1.67×`) or `50 -> 24 fps` (`2.08×`) forces `ffmpeg -vf fps=...` to drop irregular frames, producing alternating `20 ms / 40 ms / 60 ms` steps. That cadence jitter directly affects TrackNetV3's 8-frame temporal windows (`TrackNetV3OnnxTracker`) and frame-based ballistic derivatives (`clean_shuttle_track`), which is why **`25 fps` achieves roughly half the median shuttle 2D error of `30 fps` (`1.49 px` vs. `2.84 px`) and beats `24 fps` across shuttle 2D/3D error, playtime IoU, and peak speed stability**.
   - Avoid `30 fps` (slower than `25 fps` with worse shuttle 2D precision) and `24 fps` (negligible speed gain over `25 fps` while doubling 3D court error to `0.698 m` and spiking peak speed `+39.9%`) on `50 fps` sources.
   - For `60 fps` sources, prefer `30 fps` (`60/2`) or `10 fps` (`60/6`) by the same integer-divisor rule.

2. **Built-in `--sample-fps` vs. Pre-Transcoding**
   - `VideoReader` (`src/goodminton/video/reader.py`) already invokes `-vf fps=...` on the fly during decoding—no temporary transcoded MP4 or extra H.264 compression pass is needed (`131.0 s` via `--sample-fps 25` vs. `134.3 s` total for transcode + `pre_25`).
   - Furthermore, `run_analysis` (`src/goodminton/pipeline.py`) scales `player_max_occlusion_frames` (`90 -> 75`), `player_smooth_window` (`9 -> 7`), and `player_hampel_window` (`7 -> 7`) **only when `cfg.sample_fps` is set** (`use_sample_fps = True`). Running on a pre-transcoded 25 fps file without `--sample-fps` leaves those windows at their unscaled 30-fps defaults.

3. **Why Shuttle Metrics Degrade at `<= 15 fps`**
   - Several thresholds in `src/goodminton/shuttle/postprocess.py` (such as hit-reversal detection `dt <= 3` frames and `bridge_max_gap = 18` frames) and TrackNetV3's 8-frame motion gating operate in frame counts rather than seconds.
   - Player tracking and multimodal `detect_playtime` (which operates in `0.2 s` time bins plus 48 kHz audio) remain accurate down to `10 fps` (`r = 0.9995`, playtime `F1 = 0.9921`), whereas shuttle 2D/3D tracking and launch speeds drift sharply below `25 fps`.

---

## 4. Recommended CLI Commands

- **Local full analytics on a 50 fps video (built-in 25 fps default cap):**
  ```bash
  goodminton analyze sample_videos/DJI_20261205083420_0066_D.MP4 \
    --calibration outputs/calibrations/DJI_20261205083420_0066_D.json
  ```
  *(Automatically keeps native fps if the source video is already `<= 25 fps`. Pass `--sample-fps 0` to force native 50 fps.)*

- **Local fast heatmap + idle-trimmed video (4× speedup):**
  ```bash
  goodminton analyze sample_videos/DJI_20261205083420_0066_D.MP4 \
    --calibration outputs/calibrations/DJI_20261205083420_0066_D.json \
    --sample-fps 10 \
    --export-playtime
  ```

- **Google Colab batch processing (uses 25 fps cap by default; `--sample-fps 0` for native):**
  ```bash
  goodminton colab-batch "Badminton Matches 2026" --gpu L4
  ```
