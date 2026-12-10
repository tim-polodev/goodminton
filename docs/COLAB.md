# Running Goodminton on Google Colab (GPU)

Google Colab GPUs (**L4**, **A100**, or **T4**) run Goodminton several times faster than local CPU/MPS by accelerating YOLO11 in full FP32 precision (`cuda`, preserving Far-court recall), `yolo11s-pose` keypoints (for occluded-teammate hip depth), TrackNetV3 via ONNX Runtime `CUDAExecutionProvider`, and hardware encoding (`h264_nvenc` when supported, else multi-threaded `libx264`). Pass `--no-pose` only if you want a faster draft without pose keypoints.

> **Google AI Ultra / Colab Compute Units:** Google AI Ultra plans include **2,000 Compute Units (CUs)/month**. Analyzing and rendering a ~7.5-minute `1.6 GB` `1080×1920` match typically takes **~8–12 min on L4 (~0.3–0.6 CUs)** or **~5–8 min on A100 (~0.5–1.5 CUs)**, and Cell 7 calls `runtime.unassign()` automatically when done so idle time does not burn units.

---

## Step 0: Choose Repository Source (Public GitHub Clone or Drive Zip)

`colab_analyze.ipynb` clones `https://github.com/tim-polodev/goodminton.git` (`main`) directly by default.

**Alternative (for local uncommitted changes or offline branches):** Create a clean zip of your repo (excluding videos, outputs, weights, and `.venv`):

```bash
git archive --format=zip --output=goodminton.zip HEAD
```

Upload `goodminton.zip` into your Google Drive folder (`MyDrive/goodminton/goodminton.zip`) and set `USE_DRIVE_ZIP = True` in Cell 2 of the notebook.

---

## Step 1: Prepare Google Drive

Create a folder in Google Drive at:

```text
MyDrive/goodminton/
├── match.mp4           # Your input match video
└── calibration.json    # Optional (reuse your local calibration to skip auto-calibration)
```

*(If `calibration.json` is omitted, Goodminton automatically runs court auto-calibration on the video.)*

---

## Step 2: *(Optional)* Add a Read-Only `GITHUB_TOKEN` for Private Forks

Because `tim-polodev/goodminton` is public, **no `GITHUB_TOKEN` is required** out of the box. Only configure this if you point `REPO_URL` in Cell 2 to a private fork:

1. In GitHub, go to **Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token**.
2. Restrict **Repository access** to **Only select repositories → `goodminton`**.
3. Under **Repository permissions**, set **Contents: Read-only** and generate the token.
4. In Google Colab, click the **Secrets** icon (key icon in the left sidebar):
   - Name: `GITHUB_TOKEN`
   - Value: paste your fine-grained PAT
   - Toggle **Notebook access** ON for `colab_analyze.ipynb`.

---

## Step 3: Open `notebooks/colab_analyze.ipynb` and Pick a GPU

1. Upload [`notebooks/colab_analyze.ipynb`](../notebooks/colab_analyze.ipynb) to Google Drive (or open it directly from GitHub in Colab via **File → Open notebook → GitHub** once pushed).
2. Select **Runtime → Change runtime type**:
   - **L4 GPU** *(recommended balance)*: Fast (~8–12 min total), low burn (~2–3 CUs/hr), supports `BATCH_SIZE = 32`.
   - **A100 GPU** *(fastest)*: ~5–8 min total, higher burn (~6–11 CUs/hr), `BATCH_SIZE = 32`.
   - **T4 GPU** *(fallback)*: lowest burn (`~1.32 CUs/hr`), supports `BATCH_SIZE = 16`. On a 7.5-minute `1080×1920` match with full FP32 + Pose ON, tracking + heatmap take `~40 min (~0.85 CUs)` and adding `libx264` rendering takes `~62 min (~1.44 CUs)`. *(Tip: omit `--render-video` on T4 and run `goodminton render` locally on macOS via `h264_videotoolbox` in ~2 min to save ~35–40% Compute Units.)*
3. Review player names (`NEAR1`, `NEAR2`, `FAR1`, `FAR2`) and `VIDEO_NAME` / `OUTPUT_NAME` in Cell 2.

---

## Step 4: Run All Cells & Verify GPU Acceleration

Click **Runtime → Run all** (or run Cells 1–7 in order). Confirm GPU acceleration is active in the outputs:

1. **Cell 3 hardware summary** should show:
   - `PyTorch CUDA       : True (...)`
   - `ONNX Providers     : ['CUDAExecutionProvider', 'CPUExecutionProvider']` (or with `TensorrtExecutionProvider`)
   - `Selected Encoder   : h264_nvenc` (or `libx264` if the host container lacks NVENC driver libraries)
2. **Cell 5 live `[4/6]` log** should show:
   ```text
   [4/6] Tracking players & shuttlecock (device=cuda, pose=on, fp16=off, tracknet=CUDAExecutionProvider, batch=32, ~... frames)...
   ```
   Followed by `[Track]` and `[Render]` updates every ~5 seconds with frame count, FPS, and ETA.

---

## Step 5: Download Results & Confirm Runtime Disconnect

- Cell 6 copies `annotated.mp4`, `heatmap.png`, `match_analysis.json`, `rallies.csv`, and `shots.csv` back to `MyDrive/goodminton/outputs/<OUTPUT_NAME>/`, displays `heatmap.png` inline, and verifies `annotated.mp4` is non-empty.
- Cell 7 syncs the filesystem and calls `runtime.unassign()` when `AUTO_DISCONNECT = True` so Colab disconnects immediately when finished.
- Note that downloaded model weights (`yolo11m.pt`, `yolo11s-pose.pt`, `tracknet3_fp32.onnx`) are cached in `MyDrive/goodminton/model_cache/` so subsequent Colab runs start much faster.

---

## Troubleshooting

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| `git clone` fails with authentication / 403 error | Pointing `REPO_URL` to a private fork with missing/expired `GITHUB_TOKEN` | Verify `GITHUB_TOKEN` exists in Colab Secrets with **Notebook access** toggled ON and `Contents: Read-only`, or use the public repo / `USE_DRIVE_ZIP = True`. |
| `[4/6]` logs `tracknet=CPUExecutionProvider` | CPU `onnxruntime` remained installed instead of `onnxruntime-gpu`, or cuDNN mismatch | Re-run Cell 3 (ensures `pip uninstall -y onnxruntime` then `pip install -q --upgrade onnxruntime-gpu>=1.19.0`) and confirm Cell 3 prints `CUDAExecutionProvider`. |
| CUDA Out of Memory (OOM) on T4 GPU | `BATCH_SIZE = 32` is too large for 15 GB T4 VRAM | Change `BATCH_SIZE = 16` in Cell 2 and re-run from Cell 2/5. |
| Auto-calibration fails on missing `calibration.json` | Difficult lighting or camera angle on median background | Upload your working `outputs/calibration.json` from your Mac to `MyDrive/goodminton/calibration.json`. |
| Slow video reads / Google Drive stalls | Reading large video directly from Drive FUSE mount | Ensure Cell 4 completed; Cell 5 always reads from `/content/work/<VIDEO_NAME>` on local SSD, not `/content/drive`. |
| `[Render]` uses `libx264` instead of `h264_nvenc` | Some Colab VM containers restrict NVENC host access | Normal fallback — `_nvenc_is_usable()` verified NVENC was unavailable and chose multi-threaded `libx264` automatically. |
| `ModuleNotFoundError: No module named 'goodminton.viz'` | Repo cloned/extracted to `/content/goodminton` while CWD is `/content`, creating a namespace package that shadows editable install | Clone/extract into `/content/goodminton_repo` instead and run `site.main(); importlib.invalidate_caches()` after `pip install --no-deps -e`. |
