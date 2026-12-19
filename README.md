# Goodminton

AI badminton doubles match video analyzer — runs locally on Apple Silicon (`mps`) / CPU or on NVIDIA CUDA GPUs (including Google Colab).

Goodminton calibrates the BWF doubles court in 3D, tracks all 4 player slots (`Near-1`, `Near-2`, `Far-1`, `Far-2`), tracks the shuttlecock with TrackNetV3 (ONNX), segments active playtime vs. idle breaks, generates calibrated court movement heatmaps, exports idle-trimmed videos, and optionally renders annotated MP4s and experimental rally/scoring analytics.

---

## Installation & Setup

### Prerequisites
- **Python**: `>=3.11,<3.14`
- **`ffmpeg` & `ffprobe`** installed and available on `PATH` (for video decoding, rotation handling, audio extraction, and encoding)
- **`uv`** (recommended) or `pip`

### Install & Run

```bash
uv sync
uv run goodminton --help
```

Or using the local virtual environment directly:

```bash
.venv/bin/goodminton --help
# or
.venv/bin/python -m goodminton.cli --help
```

Run the test suite:

```bash
uv run pytest
```

---

## CLI Command Overview

| Command | Purpose |
| :--- | :--- |
| [`goodminton clip`](#goodminton-clip) | Extract a short test clip preserving rotation and audio |
| [`goodminton calibrate-auto`](#goodminton-calibrate-auto) | Auto-detect BWF court lines and save camera calibration JSON |
| [`goodminton calibrate-ui`](#goodminton-calibrate-ui) | Launch the local FastAPI web UI for interactive court calibration |
| [`goodminton analyze`](#goodminton-analyze) | Run end-to-end player, shuttlecock, playtime, and heatmap analysis |
| [`goodminton render`](#goodminton-render) | Re-render `annotated.mp4` and `heatmap.png` from an existing `match_analysis.json` |
| [`goodminton heatmap`](#goodminton-heatmap) | Generate BWF court movement heatmaps from an existing `match_analysis.json` |
| [`goodminton trim-idle`](#goodminton-trim-idle) | Export a play-only MP4 with idle breaks between rallies removed |
| [`goodminton highlight`](#goodminton-highlight) | Export a source-quality non-idle highlight MP4 with optional `Game N` label and HUDs |
| [`goodminton eval`](#goodminton-eval) | Evaluate predicted rallies and point winners against ground truth |
| [`goodminton colab-batch`](#goodminton-colab-batch) | Provision a Colab GPU VM and batch-analyze a Google Drive folder |

---

## Command Reference

### `goodminton clip`

Extract a test clip preserving video rotation and audio.

```bash
goodminton clip VIDEO [OPTIONS]
```

| Argument / Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `VIDEO` | `PATH` | *(required)* | Input video path |
| `--start`, `-s` | `FLOAT` | `0.0` | Start time in seconds |
| `--duration`, `-d` | `FLOAT` | `60.0` | Clip duration in seconds |
| `--output`, `-o` | `PATH` | `outputs/clip.mp4` | Output clip path |

**Example:**
```bash
goodminton clip sample_videos/match.mp4 --start 120 --duration 45 -o outputs/test_45s.mp4
```

---

### `goodminton calibrate-auto`

Automatically detect BWF court lines from a temporal median background frame and solve camera intrinsics/extrinsics.

```bash
goodminton calibrate-auto VIDEO [OPTIONS]
```

| Argument / Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `VIDEO` | `PATH` | *(required)* | Input video path |
| `--output`, `-o` | `PATH` | `outputs/calibration.json` | Output calibration JSON path |
| `--debug-img` | `PATH` | `None` | Optional JPEG path showing projected court line overlay (or median frame on failure) |

**Example:**
```bash
goodminton calibrate-auto sample_videos/match.mp4 \
  -o outputs/calibrations/match.json \
  --debug-img outputs/calibrations/match_debug.jpg
```

---

### `goodminton calibrate-ui`

Launch a local FastAPI web UI (`http://127.0.0.1:8000`) to preview or manually adjust court calibration keypoints.

```bash
goodminton calibrate-ui VIDEO [OPTIONS]
```

| Argument / Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `VIDEO` | `PATH` | *(required)* | Input video path |
| `--output`, `-o` | `PATH` | `outputs/calibration.json` | Output calibration JSON path |
| `--host` | `STR` | `127.0.0.1` | Bind host |
| `--port` | `INT` | `8000` | Bind port |

**Example:**
```bash
goodminton calibrate-ui sample_videos/match.mp4 -o outputs/calibrations/match.json
```

---

### `goodminton analyze`

Run full badminton analysis (court calibration if omitted, 4-slot player tracking, shuttlecock tracking, active playtime segmentation, `heatmap.png`, `match_analysis.json`, CSV exports, and optional `annotated.mp4` / idle-trimmed MP4 / scoring / per-game highlights).

When multiple video files or a directory are passed, Goodminton writes per-game analytics to `<output-dir>/analytics/` and automatically exports source-quality non-idle highlight MP4s (`game_1_<stem>_highlight.mp4`, `game_2_<stem>_highlight.mp4`, ...) with a `Game N` label badge into `<output-dir>/highlights/` (score HUD, minimap, and court/player overlays are disabled by default and can be enabled via flags).

```bash
goodminton analyze VIDEO_OR_DIR [VIDEOS...] [OPTIONS]
```

| Argument / Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `VIDEOS` | `PATH...` | *(required)* | One or more input video paths, or a directory containing videos |
| `--calibration`, `-c` | `PATH` | `None` | Existing `calibration.json` path (or directory of `<stem>.json` calibrations for multi-video) |
| `--output-dir`, `-o` | `PATH` | `outputs` | Directory for output files (or parent of `analytics/` and `highlights/` in multi-video mode) |
| `--start` | `FLOAT` | `0.0` | Optional start offset in seconds |
| `--duration` | `FLOAT` | `None` | Optional duration limit in seconds |
| `--render-video` | `BOOL` | `False` | Render `annotated.mp4` alongside JSON/CSV/heatmap |
| `--shuttle-backend` | `tracknetv3\|motion\|none` | `tracknetv3` | Shuttlecock tracking backend |
| `--sample-fps` | `FLOAT` (`>=0.0`) | `25.0` | Target analysis frame rate cap (keeps native fps if source is `<= 25`; pass `0` for native source fps; use `10` for fast heatmaps/playtime) |
| `--preprocess` | `native_16x9\|two_band\|letterbox` | `native_16x9` | TrackNetV3 crop preprocessing mode |
| `--encoder` | `auto\|videotoolbox\|nvenc\|libx264` | `auto` | Video encoder for `--render-video` / `--export-playtime` / highlights |
| `--court-alpha` | `FLOAT` (`0.0..1.0`) | `0.18` | Opacity of court and net overlay lines (`0.0` hides them) |
| `--device` | `auto\|mps\|cuda\|cpu` | `auto` | PyTorch / inference compute device |
| `--batch-size` | `INT` (`>=8`) | `16` | Frame batch size for YOLO inference (`16` for M2/T4, `32` for L4/A100) |
| `--near1`, `--near2`, `--far1`, `--far2` | `STR` | `None` | Optional display names for player slots |
| `--enable-scoring` / `--disable-scoring` | `BOOL` | `--disable-scoring` | Enable experimental rally segmentation, 3D speed, and score HUD |
| `--heatmap` / `--no-heatmap` | `BOOL` | `--heatmap` | Generate 5-panel `heatmap.png` |
| `--pose` / `--no-pose` | `BOOL` | `--pose` | Run `yolo11s-pose` for hip/wrist keypoints (recommended for occluded depth) |
| `--minimap-shuttle` / `--no-minimap-shuttle` | `BOOL` | `--no-minimap-shuttle` | Draw experimental 3D shuttlecock position on the 2D minimap |
| `--playtime` / `--no-playtime` | `BOOL` | `--playtime` | Segment active playtime vs. idle breaks (`playtime.csv`) |
| `--playtime-heatmap` / `--full-heatmap` | `BOOL` | `--playtime-heatmap` | Filter `heatmap.png` and distance/speed stats to active playtime only |
| `--export-playtime` | `BOOL` | `False` | Export an idle-trimmed `<video_stem>_playtime.mp4` |
| `--match-type` | `auto\|singles\|doubles` | `auto` | Auto-detect `1v1` (`singles`) vs `2v2` (`doubles`), or force one |
| `--highlights` / `--no-highlights` | `BOOL` | `None` *(auto on multi-video)* | Generate non-idle highlight videos in `highlights/` |
| `--highlights-dir` | `PATH` | `<output_dir>/highlights` | Custom output directory for highlight videos |
| `--game-label` | `STR` | `None` | Optional game label badge for single-video highlight export (multi-video auto-labels `Game 1`, `Game 2`, ...) |
| `--highlight-score` / `--no-highlight-score` | `BOOL` | `--no-highlight-score` | Show score HUD on highlight videos |
| `--highlight-minimap` / `--no-highlight-minimap` | `BOOL` | `--no-highlight-minimap` | Show 2D minimap on highlight videos |
| `--highlight-overlays` / `--no-highlight-overlays` | `BOOL` | `--no-highlight-overlays` | Show court lines, player boxes, shuttle trail, and playtime HUD on highlight videos |
| `--highlight-pad-s` | `FLOAT` (`0.0..3.0`) | `0.0` | Optional padding (seconds) before/after each active segment in highlight videos |

**Examples:**
```bash
# Default single-video run (25 fps cap on 50/60 fps sources; native fps if <= 25 fps)
goodminton analyze sample_videos/match.mp4 -c outputs/calibrations/match.json -o outputs/match_out

# Batch-analyze multiple games -> outputs/match_day/analytics/ + outputs/match_day/highlights/ (Game 1, Game 2, ...)
goodminton analyze sample_videos/game1.mp4 sample_videos/game2.mp4 -c outputs/calibrations -o outputs/match_day

# Fast heatmap + active-playtime video (~4x speedup on 50 fps sources)
goodminton analyze sample_videos/match.mp4 -c outputs/calibrations/match.json --sample-fps 10 --export-playtime

# Force native source FPS (e.g., full 50 fps) with annotated video and custom player names
goodminton analyze sample_videos/match.mp4 -c outputs/calibrations/match.json \
  --sample-fps 0 --render-video --near1 Alice --near2 Bob --far1 Carol --far2 Dave
```

---

### `goodminton render`

Re-render `annotated.mp4` (and optionally `heatmap.png`) from an existing `match_analysis.json` without re-running YOLO or TrackNetV3 tracking.

```bash
goodminton render VIDEO ANALYSIS_JSON [OPTIONS]
```

| Argument / Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `VIDEO` | `PATH` | *(required)* | Input video path |
| `ANALYSIS_JSON` | `PATH` | *(required)* | Existing `match_analysis.json` path |
| `--output`, `-o` | `PATH` | `<json_dir>/annotated.mp4` | Output annotated MP4 path |
| `--start` | `FLOAT` | `0.0` | Optional start offset in seconds |
| `--duration` | `FLOAT` | `None` | Optional duration limit in seconds |
| `--encoder` | `auto\|videotoolbox\|nvenc\|libx264` | `auto` | Video encoder |
| `--court-alpha` | `FLOAT` (`0.0..1.0`) | `0.18` | Opacity of court and net overlay lines |
| `--near1`, `--near2`, `--far1`, `--far2` | `STR` | `None` | Override display names for player slots |
| `--show-score-hud` / `--hide-score-hud` | `BOOL` | `--hide-score-hud` | Show top score HUD banner during rendering |
| `--heatmap` / `--no-heatmap` | `BOOL` | `--heatmap` | Also regenerate `heatmap.png` alongside `annotated.mp4` |
| `--reclean-shuttle` | `BOOL` | `False` | Re-run ballistic shuttle filtering and 3D reconstruction using saved tracks |
| `--update-json` / `--no-update-json` | `BOOL` | `--update-json` | Persist updated names, recleaned shuttle track, or recomputed playtime back to JSON |
| `--minimap-shuttle` / `--no-minimap-shuttle` | `BOOL` | `--no-minimap-shuttle` | Draw experimental 3D shuttlecock position on the 2D minimap |
| `--show-playtime-hud` / `--hide-playtime-hud` | `BOOL` | `--show-playtime-hud` | Draw live `IN PLAY` / `IDLE` badge and playtime clock |
| `--playtime-heatmap` / `--full-heatmap` | `BOOL` | `--playtime-heatmap` | Filter regenerated `heatmap.png` to active playtime only |
| `--recompute-playtime` | `BOOL` | `False` | Recompute active playtime segments from saved tracks + source audio before rendering |

**Example:**
```bash
goodminton render sample_videos/match.mp4 outputs/match_out/match_analysis.json \
  --reclean-shuttle --recompute-playtime --near1 Alice --near2 Bob
```

---

### `goodminton heatmap`

Render a 5-panel calibrated BWF court movement heatmap PNG (and optional per-player split PNGs) from an existing `match_analysis.json`.

```bash
goodminton heatmap ANALYSIS_JSON [OPTIONS]
```

| Argument / Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `ANALYSIS_JSON` | `PATH` | *(required)* | Existing `match_analysis.json` path |
| `--output`, `-o` | `PATH` | `<json_dir>/heatmap.png` | Output PNG path |
| `--video`, `-v` | `PATH` | `None` | Optional source video path for player crop thumbnails (defaults to path saved in JSON) |
| `--sigma-m` | `FLOAT` (`0.1..2.0`) | `0.42` | Gaussian KDE smoothing radius in meters |
| `--split` | `BOOL` | `False` | Also export individual PNGs (`*_all.png`, `*_near_1.png`, etc.) |
| `--no-names` | `BOOL` | `False` | Hide saved player names unless explicitly passed via `--near1`/`--near2`/`--far1`/`--far2` |
| `--near1`, `--near2`, `--far1`, `--far2` | `STR` | `None` | Override player display names |
| `--playtime-only` / `--all-frames` | `BOOL` | `--playtime-only` | Compute heatmap and movement stats only over active playtime segments |
| `--recompute-playtime` | `BOOL` | `False` | Recompute active playtime segments from saved tracks + source audio first |
| `--update-json` / `--no-update-json` | `BOOL` | `--update-json` | Persist recomputed playtime segments back to `match_analysis.json` |

**Example:**
```bash
goodminton heatmap outputs/match_out/match_analysis.json --split --sigma-m 0.45
```

---

### `goodminton trim-idle`

Export an upright H.264/AAC play-only MP4 containing only active playtime segments (with idle breaks between rallies removed).

```bash
goodminton trim-idle VIDEO ANALYSIS_JSON [OPTIONS]
```

| Argument / Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `VIDEO` | `PATH` | *(required)* | Input video path |
| `ANALYSIS_JSON` | `PATH` | *(required)* | Existing `match_analysis.json` path |
| `--output`, `-o` | `PATH` | `<json_dir>/<video_stem>_playtime.mp4` | Output play-only MP4 path |
| `--recompute-playtime` | `BOOL` | `False` | Recompute active playtime segments even if already present in JSON |
| `--pad-s` | `FLOAT` (`0.0..3.0`) | `0.0` | Optional padding (seconds) before/after each active segment |
| `--encoder` | `auto\|videotoolbox\|nvenc\|libx264` | `auto` | Video encoder |
| `--update-json` / `--no-update-json` | `BOOL` | `--update-json` | Persist newly computed playtime segments back to `match_analysis.json` |

**Example:**
```bash
goodminton trim-idle sample_videos/match.mp4 outputs/match_out/match_analysis.json --pad-s 0.4
```

---

### `goodminton highlight`

Export a source-quality non-idle highlight MP4 from an existing `match_analysis.json`, with an optional `Game N` badge (clean video by default; score HUD, 2D minimap, and court/player overlays disabled by default and toggleable via flags).

```bash
goodminton highlight VIDEO ANALYSIS_JSON [OPTIONS]
```

| Argument / Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `VIDEO` | `PATH` | *(required)* | Input video path |
| `ANALYSIS_JSON` | `PATH` | *(required)* | Existing `match_analysis.json` path |
| `--output`, `-o` | `PATH` | `<json_dir>/<video_stem>_highlight.mp4` | Output highlight MP4 path |
| `--game-label` | `STR` | `None` | Optional game label badge shown on top-left (e.g., `"Game 1"`) |
| `--show-score-hud` / `--hide-score-hud` | `BOOL` | `--hide-score-hud` | Show top score HUD banner during highlight rendering |
| `--show-minimap` / `--hide-minimap` | `BOOL` | `--hide-minimap` | Show 2D court minimap during highlight rendering |
| `--show-overlays` / `--hide-overlays` | `BOOL` | `--hide-overlays` | Show court wireframe, player boxes, shuttle trail, and playtime HUD |
| `--minimap-shuttle` / `--no-minimap-shuttle` | `BOOL` | `--no-minimap-shuttle` | Draw experimental 3D shuttlecock position on the 2D minimap |
| `--court-alpha` | `FLOAT` (`0.0..1.0`) | `0.18` | Opacity of court and net overlay lines (when `--show-overlays` is enabled) |
| `--pad-s` | `FLOAT` (`0.0..3.0`) | `0.0` | Optional padding (seconds) before/after each active segment |
| `--match-source-quality` / `--standard-quality` | `BOOL` | `--match-source-quality` | Match source video/audio bitrate and quality |
| `--encoder` | `auto\|videotoolbox\|nvenc\|libx264` | `auto` | Video encoder |
| `--recompute-playtime` | `BOOL` | `False` | Recompute active playtime segments even if already present in JSON |
| `--update-json` / `--no-update-json` | `BOOL` | `--update-json` | Persist recomputed playtime segments or player names back to `match_analysis.json` |
| `--allow-empty` | `BOOL` | `False` | Exit 0 with a warning instead of failing if no active playtime segments are found |
| `--near1`, `--near2`, `--far1`, `--far2` | `STR` | `None` | Override player display names |

**Example:**
```bash
goodminton highlight sample_videos/match.mp4 outputs/match_out/match_analysis.json --game-label "Game 1"
```

---

### `goodminton eval`

Evaluate predicted rally counts, rally timestamps (`±1.5 s` match window), and point winners against a ground-truth JSON file containing a `rallies` list (`start_s`, `end_s`, optional `winner_side`).

```bash
goodminton eval PREDICTION GROUND_TRUTH
```

| Argument | Type | Description |
| :--- | :--- | :--- |
| `PREDICTION` | `PATH` | Predicted `match_analysis.json` path |
| `GROUND_TRUTH` | `PATH` | Ground-truth JSON path with `rallies` list |

**Example:**
```bash
goodminton eval outputs/match_out/match_analysis.json ground_truth.json
```

---

### `goodminton colab-batch`

Provision a Google Colab GPU VM (`google-colab-cli`), mount Google Drive, estimate Compute Unit (CU) cost, and batch-analyze all videos in a Drive folder into `<drive_folder>/analytics/`.

```bash
goodminton colab-batch [DRIVE_FOLDER] [OPTIONS]
```

| Argument / Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `DRIVE_FOLDER` | `STR` | `None` | Google Drive folder URL, folder ID, or Drive path (required unless `--list-vms` is passed) |
| `--gpu` | `L4\|T4\|G4\|A100\|H100\|CPU` | `None` | Colab VM accelerator shape (prompted after listing VMs if omitted) |
| `--high-mem` | `BOOL` | `False` | Request high-RAM VM shape (supported on `T4`, `A100`, `CPU`; ignored on `L4`) |
| `--auth` | `adc\|oauth2` | `oauth2` | `google-colab-cli` auth strategy (`oauth2` includes Drive/Colab scopes) |
| `--session`, `-s` | `STR` | `None` | Optional custom Colab CLI session name |
| `--batch-size` | `INT` (`>=8`) | `None` | Override YOLO batch size (`32` on `L4/A100/G4/H100`, `16` on `T4`) |
| `--render-video` / `--no-render-video` | `BOOL` | `--render-video` | Render annotated MP4 videos alongside heatmaps |
| `--pose` / `--no-pose` | `BOOL` | `--pose` | Enable YOLO pose keypoints during analysis |
| `--sample-fps` | `FLOAT` (`>=0.0`) | `25.0` | Target analysis frame rate cap (`0` for native source fps; keeps native if source is `<= 25`) |
| `--court-alpha` | `FLOAT` (`0.0..1.0`) | `0.18` | Opacity of court and net overlay lines |
| `--export-playtime` | `BOOL` | `False` | Also export idle-trimmed `<stem>_playtime.mp4` for each video |
| `--match-type` | `auto\|singles\|doubles` | `auto` | Auto-detect `1v1` (`singles`) vs `2v2` (`doubles`), or force one |
| `--highlights` / `--no-highlights` | `BOOL` | `None` *(auto on multi-video)* | Generate non-idle game highlight MP4s in `<drive_folder>/highlights/` (`game_1_<stem>_highlight.mp4`, ...) |
| `--highlights-only` | `BOOL` | `False` | Only generate highlight videos from existing `analytics/<stem>_match_analysis.json` without running tracking |
| `--render-only` | `BOOL` | `False` | Only re-render `<stem>_annotated.mp4` from existing `analytics/<stem>_match_analysis.json` without running tracking |
| `--highlight-score` / `--no-highlight-score` | `BOOL` | `--no-highlight-score` | Show score HUD on highlight videos |
| `--highlight-minimap` / `--no-highlight-minimap` | `BOOL` | `--no-highlight-minimap` | Show 2D minimap on highlight videos |
| `--highlight-overlays` / `--no-highlight-overlays` | `BOOL` | `--no-highlight-overlays` | Show court lines, player boxes, shuttle trail, and playtime HUD on highlight videos |
| `--highlight-pad-s` | `FLOAT` (`0.0..3.0`) | `0.0` | Optional padding (seconds) before/after each active segment in highlight videos |
| `--calibrations-dir` | `PATH` | `outputs/calibrations` | Local folder with matching `<stem>.json` calibrations to upload and reuse on Colab |
| `--overwrite` | `BOOL` | `False` | Re-analyze videos that already have outputs in `<drive_folder>/analytics/` |
| `--keep-vm` | `BOOL` | `False` | Keep the Colab VM running after finishing instead of stopping it automatically |
| `--yes`, `-y` | `BOOL` | `False` | Skip confirmation prompts (defaults to `L4` if `--gpu` omitted) |
| `--list-vms` | `BOOL` | `False` | List available Colab VM shapes and live CU balance, then exit |

**Examples:**
```bash
# Check available Colab GPUs and live CU balance
goodminton colab-batch --list-vms

# Batch-analyze a Drive folder on an L4 GPU (25 fps default cap)
goodminton colab-batch "Badminton Matches 2026" --gpu L4 --export-playtime

# Generate highlights only from existing analytics/ in Drive (skips ML tracking)
goodminton colab-batch "https://drive.google.com/drive/folders/<FOLDER_ID>" --highlights-only --gpu L4
```

---

## Typical End-to-End Workflow

```bash
# 1. Calibrate the court once per camera setup (auto or interactive UI)
goodminton calibrate-auto sample_videos/match.mp4 \
  -o outputs/calibrations/match.json \
  --debug-img outputs/calibrations/match_debug.jpg

# 2. Analyze match (defaults to 25 fps cap; generates JSON, CSVs, and heatmap.png)
goodminton analyze sample_videos/match.mp4 \
  -c outputs/calibrations/match.json \
  -o outputs/match_out

# 3. Render annotated video or export play-only highlights without re-tracking
goodminton render sample_videos/match.mp4 outputs/match_out/match_analysis.json
goodminton trim-idle sample_videos/match.mp4 outputs/match_out/match_analysis.json
```

---

## Camera & Video Requirements

- **Camera placement:** Stationary rear-court camera behind the near baseline (no pan/zoom during the match).
- **Aspect ratios & rotation:** Supports both **16:9 landscape** and **9:16 vertical/portrait** videos; `ffmpeg`/`ffprobe` display-matrix rotation tags are handled automatically.
- **Audio (optional):** Matches with 48 kHz audio benefit from acoustic racket-impact onset fusion for active playtime segmentation and hit timing; silent videos fall back cleanly to visual shuttle + player kinematics.

---

## GPU / CUDA & Colab Setup Notes

- **macOS (Apple Silicon):** PyTorch MPS and ONNX Runtime CoreML/CPU work out of the box via `uv sync`.
- **Linux / Windows NVIDIA CUDA:** Install CUDA-enabled PyTorch and replace CPU `onnxruntime` with `onnxruntime-gpu>=1.19.0` (`pip uninstall -y onnxruntime && pip install onnxruntime-gpu>=1.19.0`) so TrackNetV3 uses `CUDAExecutionProvider`.
- **Colab batch CLI (`goodminton colab-batch`):** Requires `google-colab-cli` (`colab` binary on `PATH` or `~/.local/bin/colab`) authenticated via `--auth oauth2` or `adc`. For notebook-only Colab runs, see [docs/COLAB.md](docs/COLAB.md).

---

## Output Artifacts

Running `goodminton analyze` writes the following to `--output-dir` (default `outputs/`):

| Artifact | Description |
| :--- | :--- |
| `match_analysis.json` | Full structured match payload (calibration, per-frame players, shuttle track, active playtime segments, rallies/shots) |
| `heatmap.png` | 5-panel calibrated BWF court movement KDE heatmap (`All Players` + 4 player slots) |
| `playtime.csv` | Timestamped active-play vs. idle intervals (`start_s`, `end_s`, `duration_s`) |
| `rallies.csv` / `shots.csv` | Experimental rally boundaries and shot speed metrics (populated when `--enable-scoring` is used) |
| `annotated.mp4` | Optional rendered overlay video with 2D minimap, player boxes, and live playtime badge (`--render-video`) |
| `<video_stem>_playtime.mp4` | Optional idle-trimmed highlight MP4 containing only active playtime (`--export-playtime`) |
| `highlights/game_<N>_<video_stem>_highlight.mp4` | Source-quality non-idle highlight MP4 with `Game N` label badge (generated automatically for multi-video runs) |

---

## Further Documentation

- [docs/TRACKING.md](docs/TRACKING.md) — Architecture, 3D court geometry, 4-slot tracker, TrackNetV3, active playtime segmentation, and configuration defaults
- [docs/FPS_BENCHMARK.md](docs/FPS_BENCHMARK.md) — Empirical 50 fps vs. 30/25/24/15/10 fps speedup and deviation benchmark
- [docs/COLAB.md](docs/COLAB.md) — Manual Google Colab GPU notebook setup (`notebooks/colab_analyze.ipynb`)
- [docs/plans/gcp-colab-event-workflow.md](docs/plans/gcp-colab-event-workflow.md) — Reference event-driven GCP + Colab batch architecture

---

## Contributing & Security

- Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) and our [Code of Conduct](CODE_OF_CONDUCT.md).
- To report a security vulnerability privately, please follow [SECURITY.md](SECURITY.md).

---

## License & Acknowledgments

- **License:** [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE).
- **YOLO11 (`ultralytics`):** Player and pose detection uses [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), licensed under **AGPL-3.0**.
- **TrackNetV3:** Shuttlecock tracking uses the ONNX weights published at [`jinergenkai/badminton-analysis-web`](https://huggingface.co/jinergenkai/badminton-analysis-web), verified on download via SHA-256 checksum.
