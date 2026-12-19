"""Local orchestrator to provision a Colab GPU VM, mount Google Drive, estimate cost, and batch-analyze videos."""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import typer

from goodminton.video.reader import resolve_effective_fps

_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi"}
_TRANSIENT_EXEC_ERRORS = (
    "Connection was lost",
    "ReadTimeout",
    "Read timed out",
    "ConnectTimeout",
    "ConnectionError",
    "RemoteDisconnected",
)


@dataclass(frozen=True)
class GpuSpec:
    """Hardware profile and approximate CU burn / throughput for a Colab VM shape."""

    name: str
    vram_label: str
    batch_size: int
    default_cu_per_hr: float
    track_fps: float
    render_fps: float
    notes: str
    refine_fps: float = 90.0


COLAB_VM_CATALOG: tuple[GpuSpec, ...] = (
    GpuSpec(
        name="L4",
        vram_label="22.5 GB",
        batch_size=32,
        default_cu_per_hr=2.73,
        track_fps=16.3,
        render_fps=37.0,
        refine_fps=90.0,
        notes="Recommended speed/cost balance; may occasionally hit capacity",
    ),
    GpuSpec(
        name="T4",
        vram_label="15 GB",
        batch_size=16,
        default_cu_per_hr=1.32,
        track_fps=5.6,
        render_fps=18.0,
        refine_fps=35.0,
        notes="Most reliable availability; lowest hourly burn",
    ),
    GpuSpec(
        name="G4",
        vram_label="24 GB",
        batch_size=32,
        default_cu_per_hr=3.00,
        track_fps=14.5,
        render_fps=34.0,
        refine_fps=85.0,
        notes="Mid-tier GPU",
    ),
    GpuSpec(
        name="A100",
        vram_label="40/80 GB",
        batch_size=32,
        default_cu_per_hr=8.50,
        track_fps=26.0,
        render_fps=40.0,
        refine_fps=95.0,
        notes="Fastest mainstream GPU",
    ),
    GpuSpec(
        name="H100",
        vram_label="80 GB",
        batch_size=32,
        default_cu_per_hr=14.00,
        track_fps=34.0,
        render_fps=55.0,
        refine_fps=120.0,
        notes="Highest speed, highest CU burn",
    ),
    GpuSpec(
        name="CPU",
        vram_label="None",
        batch_size=8,
        default_cu_per_hr=0.08,
        track_fps=1.2,
        render_fps=12.0,
        refine_fps=25.0,
        notes="Fallback only; very slow for full video",
    ),
)

_VM_BY_NAME: dict[str, GpuSpec] = {spec.name.upper(): spec for spec in COLAB_VM_CATALOG}


@dataclass(frozen=True)
class ColabUsage:
    """Account-level Compute Unit balance and active burn rate."""

    balance_cu: float
    rate_cu_per_hr: float
    active_assignments: int


@dataclass(frozen=True)
class DriveFolderSpec:
    """Parsed user Drive folder reference (URL, folder ID, or Drive path)."""

    raw: str
    folder_id: str | None = None
    explicit_path: str | None = None
    hint_name: str | None = None


@dataclass
class VideoProbeInfo:
    """Metadata and existing-output status for one video in the Drive folder."""

    name: str
    stem: str
    path: str
    size_bytes: int
    width: int
    height: int
    fps: float
    duration_s: float
    nb_frames: int
    skip: bool = False
    skip_reason: str = ""
    game_number: int = 0
    highlight_only: bool = False
    render_only: bool = False


@dataclass
class VideoCostItem:
    """Estimated runtime and Compute Unit cost for one video."""

    video: VideoProbeInfo
    est_runtime_s: float
    est_cu: float


@dataclass
class BatchCostEstimate:
    """Aggregated runtime and Compute Unit cost estimate for a Drive folder batch."""

    vm: GpuSpec
    cu_per_hr: float
    rate_source: str  # "live" | "estimated"
    setup_overhead_s: float
    items: list[VideoCostItem] = field(default_factory=list)
    total_runtime_s: float = 0.0
    total_cu: float = 0.0
    low_cu: float = 0.0
    high_cu: float = 0.0


def resolve_colab_bin() -> str:
    """Locate the `colab` executable from PATH or ~/.local/bin/colab."""
    found = shutil.which("colab")
    if found:
        return found
    fallback = Path.home() / ".local" / "bin" / "colab"
    if fallback.is_file():
        return str(fallback)
    raise RuntimeError(
        "google-colab-cli (`colab`) not found. Install it with `uv tool install google-colab-cli`."
    )


def get_vm_spec(name: str) -> GpuSpec:
    """Look up a Colab VM spec by case-insensitive name."""
    key = name.strip().upper()
    if key not in _VM_BY_NAME:
        valid = ", ".join(s.name for s in COLAB_VM_CATALOG)
        raise ValueError(f"Unknown VM shape '{name}'. Choose one of: {valid}")
    return _VM_BY_NAME[key]


def parse_colab_usage(text: str) -> ColabUsage:
    """Parse `colab usage` output, ignoring any update-check banner lines."""
    bal_m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", text, re.I)
    rate_m = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/hr", text, re.I)
    assign_m = re.search(r"Active assignments:\s*(\d+)", text, re.I)
    if not bal_m or not rate_m or not assign_m:
        raise ValueError(f"Could not parse `colab usage` output:\n{text.strip()}")
    return ColabUsage(
        balance_cu=float(bal_m.group(1)),
        rate_cu_per_hr=float(rate_m.group(1)),
        active_assignments=int(assign_m.group(1)),
    )


def fetch_colab_usage(colab_bin: str, auth: str = "oauth2") -> ColabUsage | None:
    """Fetch live Compute Unit balance and hourly burn rate via `colab usage`."""
    try:
        proc = subprocess.run(
            [colab_bin, "--auth", auth, "usage"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
        if proc.returncode != 0:
            return None
        return parse_colab_usage(combined)
    except Exception:
        return None


def format_vm_table(usage: ColabUsage | None) -> str:
    """Render an aligned table of available Colab VM shapes and current CU balance."""
    lines: list[str] = []
    if usage is not None:
        lines.append(
            f"Colab Account: {usage.balance_cu:.2f} CUs available | "
            f"active assignments: {usage.active_assignments} | "
            f"current rate: {usage.rate_cu_per_hr:.2f} CUs/hr"
        )
    else:
        lines.append("Colab Account: (unable to fetch live CU balance)")
    lines.append("")
    header = f"{'VM':<6} {'VRAM':<10} {'Batch':>5}  {'Est. CUs/hr':>11}  {'Est. Track':>10}  {'Notes'}"
    lines.append(header)
    lines.append("-" * len(header) + "-" * 24)
    for spec in COLAB_VM_CATALOG:
        lines.append(
            f"{spec.name:<6} {spec.vram_label:<10} {spec.batch_size:>5}  "
            f"{spec.default_cu_per_hr:>11.2f}  {spec.track_fps:>6.1f} fps  {spec.notes}"
        )
    return "\n".join(lines)


def parse_drive_folder_input(raw: str) -> DriveFolderSpec:
    """Parse a Google Drive folder URL, bare folder ID, or `/content/drive/...` path."""
    s = raw.strip()
    if not s:
        raise ValueError("Drive folder argument cannot be empty.")

    m_url = re.search(r"drive\.google\.com/drive/(?:u/\d+/)?folders/([A-Za-z0-9_-]+)", s)
    if m_url:
        return DriveFolderSpec(raw=s, folder_id=m_url.group(1))

    m_id = re.search(r"[?&]id=([A-Za-z0-9_-]+)", s)
    if m_id and "drive.google.com" in s:
        return DriveFolderSpec(raw=s, folder_id=m_id.group(1))

    if s.startswith("/content/drive/"):
        return DriveFolderSpec(raw=s, explicit_path=s.rstrip("/"))

    if "/" not in s and " " not in s and re.fullmatch(r"[A-Za-z0-9_-]{20,}", s):
        return DriveFolderSpec(raw=s, folder_id=s)

    rel = s.lstrip("/")
    if rel.startswith("MyDrive/") or rel.startswith("Shareddrives/"):
        return DriveFolderSpec(raw=s, explicit_path=f"/content/drive/{rel}".rstrip("/"))
    return DriveFolderSpec(raw=s, explicit_path=f"/content/drive/MyDrive/{rel}".rstrip("/"))


def fetch_public_drive_folder_name(folder_id: str, timeout_s: float = 8.0) -> str | None:
    """Best-effort fetch of a link-shared Drive folder's display name from its HTML title."""
    url = f"https://drive.google.com/drive/folders/{folder_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            chunk = resp.read(128 * 1024).decode("utf-8", errors="ignore")
    except Exception:
        return None
    m = re.search(r"<title>(.*?)</title>", chunk, flags=re.I | re.S)
    if not m:
        return None
    title = html.unescape(m.group(1)).strip()
    suffix = " - Google Drive"
    if title.endswith(suffix):
        name = title[: -len(suffix)].strip()
    else:
        name = title
    if not name or name.lower() in {"google drive", "sign in", "meet google drive"}:
        return None
    return name


def estimate_video_runtime_s(
    video: VideoProbeInfo,
    spec: GpuSpec,
    render_video: bool = True,
    sample_fps: float | None = 25.0,
    enable_pose: bool = True,
    generate_highlights: bool = False,
) -> float:
    """Estimate analysis + render duration (seconds) for one video on `spec`."""
    fps = video.fps if video.fps > 0 else 30.0
    nb_frames = video.nb_frames if video.nb_frames > 0 else max(1, int(round(video.duration_s * fps)))
    if video.render_only:
        return (float(nb_frames) / max(1.0, spec.render_fps)) + 35.0
    if generate_highlights or video.highlight_only:
        hl_fps = max(1.0, spec.render_fps * 1.25)
        hl_s = (float(nb_frames) * 0.50 / hl_fps) + max(0.0, video.duration_s) * 0.15
    else:
        hl_s = 0.0
    if video.highlight_only:
        return hl_s + 35.0
    eff_fps, use_sample_fps = resolve_effective_fps(fps, sample_fps)
    if use_sample_fps:
        eff_frames = max(1.0, video.duration_s * eff_fps)
    else:
        eff_frames = float(nb_frames)
    pose_factor = 1.0 if enable_pose else 0.72
    track_s = (eff_frames / max(0.5, spec.track_fps)) * pose_factor
    refine_s = eff_frames / max(5.0, spec.refine_fps)
    render_s = (float(nb_frames) / max(1.0, spec.render_fps)) if render_video else 0.0
    per_video_io_s = 95.0
    return track_s + refine_s + render_s + hl_s + per_video_io_s


def estimate_batch_cost(
    videos: list[VideoProbeInfo],
    spec: GpuSpec,
    live_cu_per_hr: float | None = None,
    render_video: bool = True,
    sample_fps: float | None = 25.0,
    enable_pose: bool = True,
    setup_overhead_s: float = 150.0,
    generate_highlights: bool = False,
) -> BatchCostEstimate:
    """Estimate itemized and total runtime + Colab Compute Unit cost for a video batch."""
    if live_cu_per_hr is not None and live_cu_per_hr > 0:
        cu_hr = float(live_cu_per_hr)
        rate_source = "live"
    else:
        cu_hr = spec.default_cu_per_hr
        rate_source = "estimated"

    items: list[VideoCostItem] = []
    run_s = 0.0
    for v in videos:
        if v.skip:
            items.append(VideoCostItem(video=v, est_runtime_s=0.0, est_cu=0.0))
            continue
        sec = estimate_video_runtime_s(
            v,
            spec,
            render_video=render_video,
            sample_fps=sample_fps,
            enable_pose=enable_pose,
            generate_highlights=generate_highlights,
        )
        run_s += sec
        items.append(VideoCostItem(video=v, est_runtime_s=sec, est_cu=cu_hr * (sec / 3600.0)))

    has_active = any(not v.skip for v in videos)
    total_s = (run_s + setup_overhead_s) if has_active else 0.0
    total_cu = cu_hr * (total_s / 3600.0)
    return BatchCostEstimate(
        vm=spec,
        cu_per_hr=cu_hr,
        rate_source=rate_source,
        setup_overhead_s=setup_overhead_s if has_active else 0.0,
        items=items,
        total_runtime_s=total_s,
        total_cu=total_cu,
        low_cu=total_cu * 0.75,
        high_cu=total_cu * 1.25,
    )


def _fmt_mmss(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    return f"{m}m{s:02d}s"


def format_cost_table(est: BatchCostEstimate, balance_cu: float | None = None) -> str:
    """Format an itemized runtime & Compute Unit cost estimate table."""
    lines: list[str] = []
    header = (
        f"{'Video':<30} {'Res / FPS':<17} {'Dur':>8} {'Size':>8} "
        f"{'Status':<10} {'Est. Time':>10} {'Est. CUs':>9}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for item in est.items:
        v = item.video
        disp_name = v.name if len(v.name) <= 30 else (v.name[:27] + "...")
        res_fps = f"{v.width}x{v.height}@{v.fps:.0f}"
        size_mb = v.size_bytes / (1024.0 * 1024.0)
        size_str = f"{size_mb / 1024.0:.2f}GB" if size_mb >= 1024.0 else f"{size_mb:.0f}MB"
        status = (
            "SKIP"
            if v.skip
            else ("RND-ONLY" if v.render_only else ("HL-ONLY" if v.highlight_only else "RUN"))
        )
        t_str = "-" if v.skip else _fmt_mmss(item.est_runtime_s)
        cu_str = "-" if v.skip else f"{item.est_cu:.2f}"
        lines.append(
            f"{disp_name:<30} {res_fps:<17} {_fmt_mmss(v.duration_s):>8} {size_str:>8} "
            f"{status:<10} {t_str:>10} {cu_str:>9}"
        )
    lines.append("-" * len(header))
    to_run = sum(1 for item in est.items if not item.video.skip)
    skipped = len(est.items) - to_run
    lines.append(
        f"Summary: {to_run} video(s) to analyze, {skipped} skipped | "
        f"VM={est.vm.name} (batch={est.vm.batch_size}, rate={est.cu_per_hr:.2f} CUs/hr [{est.rate_source}])"
    )
    lines.append(
        f"Estimated total time (incl. ~{_fmt_mmss(est.setup_overhead_s)} setup): "
        f"{_fmt_mmss(est.total_runtime_s)}"
    )
    lines.append(
        f"Estimated Compute Units: ~{est.total_cu:.2f} CUs "
        f"(range {est.low_cu:.2f} - {est.high_cu:.2f} CUs)"
    )
    if balance_cu is not None:
        rem = max(0.0, balance_cu - est.total_cu)
        lines.append(
            f"Account balance: {balance_cu:.2f} CUs -> ~{rem:.2f} CUs remaining after batch"
        )
    return "\n".join(lines)


def build_repo_zip(repo_root: Path, dest_zip: Path) -> Path:
    """Package `pyproject.toml`, readme metadata, and `src/goodminton/**` into a compact zip for Colab upload."""
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    pyproject = repo_root / "pyproject.toml"
    src_pkg = repo_root / "src" / "goodminton"
    if not pyproject.is_file() or not src_pkg.is_dir():
        raise FileNotFoundError(
            f"Expected Goodminton repo layout under {repo_root} (pyproject.toml + src/goodminton)."
        )

    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(pyproject, arcname="pyproject.toml")
        for extra_name in ("README.md", "LICENSE", "PLAN.md"):
            extra = repo_root / extra_name
            if extra.is_file():
                zf.write(extra, arcname=extra_name)
        for p in sorted(src_pkg.rglob("*")):
            if not p.is_file():
                continue
            if "__pycache__" in p.parts or p.suffix in {".pyc", ".pyo"} or p.name == ".DS_Store":
                continue
            zf.write(p, arcname=str(p.relative_to(repo_root)))
    return dest_zip


def _build_probe_script(
    explicit_path: str | None,
    hint_name: str | None,
    render_video: bool,
    overwrite: bool,
    highlights: bool | None = None,
    highlights_only: bool = False,
    render_only: bool = False,
) -> str:
    cfg = json.dumps(
        {
            "explicit_path": explicit_path,
            "hint_name": hint_name,
            "render_video": render_video,
            "overwrite": overwrite,
            "highlights": highlights,
            "highlights_only": highlights_only,
            "render_only": render_only,
            "video_exts": sorted(_VIDEO_EXTS),
        }
    )
    return f"""import json
import subprocess
from pathlib import Path

CFG = json.loads({cfg!r})
DRIVE_ROOT = Path("/content/drive")
MY_DRIVE = DRIVE_ROOT / "MyDrive"
SHARED_DRIVES = DRIVE_ROOT / "Shareddrives"


def _top_level_dirs():
    dirs = []
    for base in (MY_DRIVE, SHARED_DRIVES):
        if base.exists():
            for p in sorted(base.iterdir()):
                if p.is_dir() and not p.name.startswith("."):
                    dirs.append(str(p))
    return dirs[:40]


def _resolve_folder():
    exp = CFG.get("explicit_path")
    if exp:
        p = Path(exp)
        return p if p.is_dir() else None
    hint = CFG.get("hint_name")
    if hint:
        candidates = []
        for base in (MY_DRIVE, SHARED_DRIVES):
            if not base.exists():
                continue
            # BFS up to depth 4 to avoid scanning massive trees
            queue = [(base, 0)]
            while queue:
                cur, depth = queue.pop(0)
                if depth >= 4:
                    continue
                try:
                    children = sorted(cur.iterdir())
                except Exception:
                    continue
                for child in children:
                    if not child.is_dir() or child.name.startswith("."):
                        continue
                    if child.name == hint:
                        candidates.append(child)
                    elif child.name.lower() == hint.lower():
                        candidates.append(child)
                    if len(candidates) >= 5:
                        break
                    queue.append((child, depth + 1))
                if len(candidates) >= 5:
                    break
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            return candidates[0]
    return None


def _probe_video(vpath: Path):
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", str(vpath),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    w, h, fps, dur, nb = 1920, 1080, 30.0, 0.0, 0
    if proc.returncode == 0 and proc.stdout:
        info = json.loads(proc.stdout)
        vs = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
        if vs:
            cw, ch = int(vs.get("width", 1920)), int(vs.get("height", 1080))
            rot = 0
            for sd in vs.get("side_data_list", []):
                if "rotation" in sd:
                    rot = int(round(float(sd["rotation"])))
            if not rot and "rotate" in vs.get("tags", {{}}):
                rot = int(round(float(vs["tags"]["rotate"])))
            w, h = (ch, cw) if abs(rot) in (90, 270) else (cw, ch)
            fr = vs.get("avg_frame_rate") or vs.get("r_frame_rate") or "30/1"
            if "/" in fr:
                a, b = fr.split("/", 1)
                fps = float(a) / float(b) if float(b) != 0 else 30.0
            else:
                fps = float(fr)
            dur = float(vs.get("duration") or info.get("format", {{}}).get("duration") or 0.0)
            nb_raw = vs.get("nb_frames")
            nb = int(nb_raw) if nb_raw else int(round(dur * fps))
    return w, h, fps, dur, nb


def _gpu_info():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip().splitlines()[0]
    except Exception:
        pass
    return "CPU"


folder = _resolve_folder()
if folder is None:
    payload = {{
        "found": False,
        "resolved_path": None,
        "gpu": _gpu_info(),
        "top_dirs": _top_level_dirs(),
        "videos": [],
    }}
    print("GOODMINTON_PROBE_JSON:" + json.dumps(payload), flush=True)
else:
    analytics_dir = folder / "analytics"
    highlights_dir = folder / "highlights"
    exts = set(CFG["video_exts"])
    candidate_paths = []
    for p in sorted(folder.iterdir()):
        if not p.is_file():
            continue
        if p.name.startswith(".") or p.name.startswith("._"):
            continue
        if p.suffix.lower() not in exts:
            continue
        if (
            p.stem.endswith("_annotated")
            or p.stem.endswith("_playtime")
            or p.stem.endswith("_highlight")
        ):
            continue
        sz = p.stat().st_size
        if sz < 5 * 1024 * 1024:
            continue
        candidate_paths.append((p, sz))

    only_hl_mode = bool(CFG.get("highlights_only"))
    only_rnd_mode = bool(CFG.get("render_only"))
    eff_highlights = (
        False
        if only_rnd_mode
        else (
            True
            if only_hl_mode
            else ((len(candidate_paths) > 1) if CFG.get("highlights") is None else bool(CFG.get("highlights")))
        )
    )
    videos = []
    for game_num, (p, sz) in enumerate(candidate_paths, start=1):
        w, h, fps, dur, nb = _probe_video(p)
        has_hm = (analytics_dir / f"{{p.stem}}_heatmap.png").is_file()
        has_vid = (analytics_dir / f"{{p.stem}}_annotated.mp4").is_file()
        has_json = (analytics_dir / f"{{p.stem}}_match_analysis.json").is_file()
        hl_path = highlights_dir / f"game_{{game_num}}_{{p.stem}}_highlight.mp4"
        render_only_v = False
        if only_rnd_mode:
            highlight_only = False
            if not has_json:
                skip = True
                skip_reason = "no analytics JSON"
            elif (not CFG["overwrite"]) and has_vid:
                skip = True
                skip_reason = "already in analytics/"
            else:
                skip = False
                render_only_v = True
                skip_reason = ""
        elif only_hl_mode:
            if not has_json:
                skip = True
                highlight_only = False
                skip_reason = "no analytics JSON"
            elif (not CFG["overwrite"]) and hl_path.is_file():
                skip = True
                highlight_only = False
                skip_reason = "already in highlights/"
            else:
                skip = False
                highlight_only = True
                skip_reason = ""
        else:
            analytics_done = has_hm and has_json and (has_vid or not CFG["render_video"])
            highlight_done = (not eff_highlights) or hl_path.is_file()
            skip = (not CFG["overwrite"]) and analytics_done and highlight_done
            highlight_only = (not CFG["overwrite"]) and analytics_done and (not highlight_done)
            if skip:
                skip_reason = "already in analytics/ & highlights/" if eff_highlights else "already in analytics/"
            else:
                skip_reason = ""
        videos.append({{
            "name": p.name,
            "stem": p.stem,
            "path": str(p),
            "size_bytes": sz,
            "width": w,
            "height": h,
            "fps": fps,
            "duration_s": dur,
            "nb_frames": nb,
            "skip": skip,
            "skip_reason": skip_reason,
            "game_number": game_num,
            "highlight_only": highlight_only,
            "render_only": render_only_v,
        }})
    payload = {{
        "found": True,
        "resolved_path": str(folder),
        "gpu": _gpu_info(),
        "top_dirs": [],
        "videos": videos,
    }}
    print("GOODMINTON_PROBE_JSON:" + json.dumps(payload), flush=True)
"""


def _build_setup_script(use_gpu: bool, lightweight: bool = False) -> str:
    if lightweight:
        deps_block = """_run([
    sys.executable, "-m", "pip", "install", "-q", "--upgrade",
    "typer>=0.12.0", "fastapi>=0.115.0", "uvicorn[standard]>=0.30.0",
    "python-multipart>=0.0.9", "pydantic>=2.0.0", "pyyaml>=6.0.1",
    "scipy>=1.13.0", "opencv-python-headless>=4.10.0",
])
"""
        verify_block = """import goodminton
import torch
from goodminton.viz.renderer import _select_video_encoder_args

cuda_ok = torch.cuda.is_available()
gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
enc_args = _select_video_encoder_args("auto")
print("=" * 60, flush=True)
print(f"Goodminton       : {goodminton.__file__}", flush=True)
print(f"PyTorch CUDA     : {cuda_ok} ({gpu_name}, torch {torch.__version__})", flush=True)
print(f"Selected Encoder : {enc_args[1] if len(enc_args) > 1 else enc_args}", flush=True)
print("=" * 60, flush=True)
print("GOODMINTON_SETUP_OK", flush=True)
"""
    else:
        ort_cmd = (
            '_run([sys.executable, "-m", "pip", "uninstall", "-y", "onnxruntime"], check=False)\n'
            '_run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "onnxruntime-gpu>=1.19.0"])\n'
            if use_gpu
            else '_run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "onnxruntime>=1.19.0"])\n'
        )
        deps_block = f"""_run([
    sys.executable, "-m", "pip", "install", "-q", "--upgrade",
    "lap>=0.5.12", "typer>=0.12.0", "ultralytics>=8.3.0",
    "fastapi>=0.115.0", "uvicorn[standard]>=0.30.0", "python-multipart>=0.0.9",
    "pydantic>=2.0.0", "pyyaml>=6.0.1", "scipy>=1.13.0", "opencv-python-headless>=4.10.0",
])
{ort_cmd}"""
        verify_block = """# Persist model weights in MyDrive/goodminton_cache/models (outside the video folder)
drive_cache = Path("/content/drive/MyDrive/goodminton_cache/models")
drive_cache.mkdir(parents=True, exist_ok=True)
local_parent = Path.home() / ".cache" / "goodminton"
local_parent.mkdir(parents=True, exist_ok=True)
local_models = local_parent / "models"
if local_models.is_symlink() or local_models.exists():
    if local_models.is_symlink():
        local_models.unlink()
    else:
        shutil.rmtree(local_models)
local_models.symlink_to(drive_cache)

# Pre-stage cached .pt weights into /content/work if already cached
work_dir = Path("/content/work")
work_dir.mkdir(parents=True, exist_ok=True)
for pt in drive_cache.glob("*.pt"):
    dst = work_dir / pt.name
    if not dst.exists():
        shutil.copy2(pt, dst)

import goodminton
import torch
import onnxruntime as ort
from goodminton.viz.renderer import _select_video_encoder_args

if hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()
    except Exception:
        pass

cuda_ok = torch.cuda.is_available()
gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
enc_args = _select_video_encoder_args("auto")
print("=" * 60, flush=True)
print(f"Goodminton       : {goodminton.__file__}", flush=True)
print(f"PyTorch CUDA     : {cuda_ok} ({gpu_name}, torch {torch.__version__})", flush=True)
print(f"ONNX Providers   : {ort.get_available_providers()}", flush=True)
print(f"Selected Encoder : {enc_args[1] if len(enc_args) > 1 else enc_args}", flush=True)
print("=" * 60, flush=True)
print("GOODMINTON_SETUP_OK", flush=True)
"""

    return f"""import importlib
import shutil
import site
import subprocess
import sys
import zipfile
from pathlib import Path

SRC_ZIP = Path("/content/goodminton_src.zip")
REPO_DIR = Path("/content/goodminton_repo")
if REPO_DIR.exists():
    shutil.rmtree(REPO_DIR)
with zipfile.ZipFile(SRC_ZIP, "r") as zf:
    zf.extractall(REPO_DIR)

def _run(cmd, check=True):
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if check and proc.returncode != 0:
        tail = "\\n".join(((proc.stdout or "") + "\\n" + (proc.stderr or "")).strip().splitlines()[-30:])
        raise RuntimeError(f"Setup command failed ({{proc.returncode}}): {{' '.join(cmd)}}\\n{{tail}}")

{deps_block}_run([sys.executable, "-m", "pip", "install", "--no-deps", "-e", str(REPO_DIR)])
site.main()
importlib.invalidate_caches()

{verify_block}"""


def _build_batch_analyze_script(
    folder_path: str,
    video_names: list[str],
    device: str,
    batch_size: int,
    render_video: bool,
    enable_pose: bool,
    sample_fps: float | None,
    court_alpha: float,
    export_playtime: bool,
    has_local_cals_zip: bool,
    generate_highlights: bool = False,
    highlight_score: bool = False,
    highlight_minimap: bool = False,
    highlight_overlays: bool = False,
    highlight_pad_s: float = 0.0,
    video_game_numbers: dict[str, int] | None = None,
    highlight_only_videos: list[str] | None = None,
    render_only_videos: list[str] | None = None,
    match_type: str = "auto",
    overwrite: bool = False,
) -> str:
    cfg = json.dumps(
        {
            "folder_path": folder_path,
            "video_names": video_names,
            "device": device,
            "batch_size": batch_size,
            "render_video": render_video,
            "enable_pose": enable_pose,
            "sample_fps": sample_fps,
            "court_alpha": court_alpha,
            "export_playtime": export_playtime,
            "has_local_cals_zip": has_local_cals_zip,
            "generate_highlights": generate_highlights,
            "highlight_score": highlight_score,
            "highlight_minimap": highlight_minimap,
            "highlight_overlays": highlight_overlays,
            "highlight_pad_s": highlight_pad_s,
            "video_game_numbers": video_game_numbers or {},
            "highlight_only_videos": highlight_only_videos or [],
            "render_only_videos": render_only_videos or [],
            "match_type": match_type,
            "overwrite": overwrite,
        }
    )
    return f"""import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

CFG = json.loads({cfg!r})
FOLDER = Path(CFG["folder_path"])
ANALYTICS_DIR = FOLDER / "analytics"
ANALYTICS_DIR.mkdir(parents=True, exist_ok=True)
HIGHLIGHTS_DIR = FOLDER / "highlights"
if CFG.get("generate_highlights"):
    HIGHLIGHTS_DIR.mkdir(parents=True, exist_ok=True)
HIGHLIGHT_ONLY = set(CFG.get("highlight_only_videos") or [])
RENDER_ONLY = set(CFG.get("render_only_videos") or [])
GAME_NUMBERS = CFG.get("video_game_numbers") or {{}}
WORK_DIR = Path("/content/work")
WORK_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_CAL_DIR = WORK_DIR / "local_calibrations"
LOCAL_CAL_DIR.mkdir(parents=True, exist_ok=True)

if CFG.get("has_local_cals_zip") and Path("/content/local_calibrations.zip").is_file():
    with zipfile.ZipFile("/content/local_calibrations.zip", "r") as zf:
        zf.extractall(LOCAL_CAL_DIR)

DRIVE_CACHE = Path("/content/drive/MyDrive/goodminton_cache/models")
DRIVE_CACHE.mkdir(parents=True, exist_ok=True)


def _find_calibration(stem: str) -> Path | None:
    candidates = [
        LOCAL_CAL_DIR / f"{{stem}}.json",
        FOLDER / "calibrations" / f"{{stem}}.json",
        FOLDER / f"{{stem}}.json",
        ANALYTICS_DIR / f"{{stem}}_calibration.json",
        FOLDER / "calibration.json",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def _stream_cmd(cmd: list[str], cwd: Path) -> int:
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    return proc.wait()


def _export_highlight_for_video(local_v: Path, json_path: Path, local_out: Path, stem: str, game_num: int) -> str | None:
    local_json = local_out / f"{{stem}}_match_analysis.json"
    if json_path != local_json:
        shutil.copy2(json_path, local_json)
    hl_name = f"game_{{game_num}}_{{stem}}_highlight.mp4"
    hl_local = local_out / hl_name
    hl_cmd = [
        sys.executable, "-m", "goodminton.cli",
        "highlight", str(local_v), str(local_json),
        "--output", str(hl_local),
        "--game-label", f"Game {{game_num}}",
        "--court-alpha", str(CFG["court_alpha"]),
        "--pad-s", str(CFG.get("highlight_pad_s", 0.0)),
        "--match-source-quality",
        "--no-update-json",
        "--allow-empty",
    ]
    if CFG.get("highlight_score"):
        hl_cmd.append("--show-score-hud")
    if CFG.get("highlight_minimap"):
        hl_cmd.append("--show-minimap")
    if CFG.get("highlight_overlays"):
        hl_cmd.append("--show-overlays")
    rc_hl = _stream_cmd(hl_cmd, cwd=WORK_DIR)
    if rc_hl != 0:
        raise RuntimeError(f"goodminton highlight failed for {{local_v.name}} (exit {{rc_hl}})")
    if not hl_local.is_file():
        print(f"Skipping Game {{game_num}} highlight ({{stem}}): no active playtime segments.", flush=True)
        return None
    shutil.copy2(hl_local, HIGHLIGHTS_DIR / hl_name)
    return hl_name


results = []
total_n = len(CFG["video_names"])
for idx, vname in enumerate(CFG["video_names"], start=1):
    src_v = FOLDER / vname
    stem = src_v.stem
    game_num = int(GAME_NUMBERS.get(vname, idx))
    local_v = WORK_DIR / vname
    local_out = WORK_DIR / f"{{stem}}_out"
    t0 = time.perf_counter()
    print("\\n" + "=" * 72, flush=True)
    print(f"[{{idx}}/{{total_n}}] Processing {{vname}} (Game {{game_num}})", flush=True)
    print("=" * 72, flush=True)
    try:
        if vname in RENDER_ONLY:
            out_name = f"{{stem}}_annotated.mp4"
            if (not CFG.get("overwrite")) and (ANALYTICS_DIR / out_name).is_file():
                print(f"Skipping {{vname}} (Game {{game_num}}): {{out_name}} already present on Drive.", flush=True)
                results.append({{
                    "video": vname,
                    "status": "skipped",
                    "elapsed_s": 0.0,
                    "files": [],
                    "highlight_file": None,
                }})
                continue
            json_src = ANALYTICS_DIR / f"{{stem}}_match_analysis.json"
            if not json_src.is_file():
                raise RuntimeError(f"Expected existing analysis JSON for render-only video: {{json_src}}")
            shutil.copy2(src_v, local_v)
            local_out.mkdir(parents=True, exist_ok=True)
            local_json = local_out / f"{{stem}}_match_analysis.json"
            shutil.copy2(json_src, local_json)
            out_mp4 = local_out / out_name
            rc_rnd = _stream_cmd(
                [
                    sys.executable, "-m", "goodminton.cli",
                    "render", str(local_v), str(local_json),
                    "--output", str(out_mp4),
                    "--court-alpha", str(CFG["court_alpha"]),
                    "--no-heatmap",
                    "--no-update-json",
                ],
                cwd=WORK_DIR,
            )
            if rc_rnd != 0 or not out_mp4.is_file():
                raise RuntimeError(f"goodminton render failed for {{vname}} (exit {{rc_rnd}})")
            shutil.copy2(out_mp4, ANALYTICS_DIR / out_name)
            elapsed = time.perf_counter() - t0
            print(f"Saved re-rendered video to {{ANALYTICS_DIR}}: {{out_name}} ({{elapsed:.1f}}s)", flush=True)
            results.append({{"video": vname, "status": "ok", "elapsed_s": round(elapsed, 1), "files": [out_name], "highlight_file": None}})
            continue

        hl_name = f"game_{{game_num}}_{{stem}}_highlight.mp4"
        vname_hl_only = vname in HIGHLIGHT_ONLY
        if not CFG.get("overwrite"):
            has_json = (ANALYTICS_DIR / f"{{stem}}_match_analysis.json").is_file()
            has_vid = (not CFG["render_video"]) or (ANALYTICS_DIR / f"{{stem}}_annotated.mp4").is_file()
            has_hl = (not CFG.get("generate_highlights")) or (HIGHLIGHTS_DIR / hl_name).is_file()
            if has_json and has_vid and has_hl:
                print(f"Skipping {{vname}} (Game {{game_num}}): outputs already present on Drive.", flush=True)
                results.append({{
                    "video": vname,
                    "status": "skipped",
                    "elapsed_s": 0.0,
                    "files": [],
                    "highlight_file": hl_name if CFG.get("generate_highlights") else None,
                }})
                continue
            if has_json and has_vid and CFG.get("generate_highlights") and not has_hl:
                vname_hl_only = True

        shutil.copy2(src_v, local_v)
        local_out.mkdir(parents=True, exist_ok=True)
        copied = []
        hl_file = None

        if vname_hl_only:
            json_src = ANALYTICS_DIR / f"{{stem}}_match_analysis.json"
            if not json_src.is_file():
                raise RuntimeError(f"Expected existing analysis JSON for highlight-only video: {{json_src}}")
            hl_file = _export_highlight_for_video(local_v, json_src, local_out, stem, game_num)
            elapsed = time.perf_counter() - t0
            print(f"Saved highlight to {{HIGHLIGHTS_DIR}}: {{hl_file}} ({{elapsed:.1f}}s)", flush=True)
            results.append({{"video": vname, "status": "ok", "elapsed_s": round(elapsed, 1), "files": [], "highlight_file": hl_file}})
            continue

        cal_path = _find_calibration(stem)
        auto_cal_out = local_out / f"{{stem}}_calibration.json"
        auto_cal_dbg = local_out / f"{{stem}}_calibration_debug.jpg"
        if cal_path is not None:
            print(f"Using calibration: {{cal_path}}", flush=True)
        else:
            print("No existing calibration found; running calibrate-auto...", flush=True)
            rc_cal = _stream_cmd(
                [
                    sys.executable, "-m", "goodminton.cli",
                    "calibrate-auto", str(local_v),
                    "--output", str(auto_cal_out),
                    "--debug-img", str(auto_cal_dbg),
                ],
                cwd=WORK_DIR,
            )
            if rc_cal != 0 or not auto_cal_out.is_file():
                raise RuntimeError(f"Auto-calibration failed for {{vname}} (exit {{rc_cal}})")
            cal_path = auto_cal_out

        cmd = [
            sys.executable, "-m", "goodminton.cli",
            "analyze", str(local_v),
            "--calibration", str(cal_path),
            "--output-dir", str(local_out),
            "--device", str(CFG["device"]),
            "--batch-size", str(CFG["batch_size"]),
            "--shuttle-backend", "tracknetv3",
            "--court-alpha", str(CFG["court_alpha"]),
            "--match-type", str(CFG.get("match_type", "auto")),
            "--playtime",
            "--playtime-heatmap",
            "--pose" if CFG["enable_pose"] else "--no-pose",
            "--render-video" if CFG["render_video"] else "--no-render-video",
        ]
        if CFG.get("sample_fps") is not None and CFG["sample_fps"] > 0:
            cmd.extend(["--sample-fps", str(CFG["sample_fps"])])
        else:
            cmd.extend(["--sample-fps", "0"])
        if CFG.get("export_playtime"):
            cmd.append("--export-playtime")
        if CFG.get("generate_highlights") and CFG.get("highlight_score"):
            cmd.append("--enable-scoring")

        rc = _stream_cmd(cmd, cwd=WORK_DIR)
        if rc != 0:
            raise RuntimeError(f"goodminton analyze failed for {{vname}} (exit {{rc}})")

        # Copy artifacts into <drive_folder>/analytics/<stem>_*
        mapping = {{
            "annotated.mp4": f"{{stem}}_annotated.mp4",
            "heatmap.png": f"{{stem}}_heatmap.png",
            "match_analysis.json": f"{{stem}}_match_analysis.json",
            "playtime.csv": f"{{stem}}_playtime.csv",
            "rallies.csv": f"{{stem}}_rallies.csv",
            "shots.csv": f"{{stem}}_shots.csv",
            f"{{stem}}_playtime.mp4": f"{{stem}}_playtime.mp4",
            f"{{stem}}_calibration.json": f"{{stem}}_calibration.json",
            f"{{stem}}_calibration_debug.jpg": f"{{stem}}_calibration_debug.jpg",
        }}
        for src_name, dst_name in mapping.items():
            sp = local_out / src_name
            if sp.is_file():
                dp = ANALYTICS_DIR / dst_name
                shutil.copy2(sp, dp)
                copied.append(dst_name)

        if CFG.get("generate_highlights"):
            hl_file = _export_highlight_for_video(
                local_v, local_out / "match_analysis.json", local_out, stem, game_num
            )

        # Persist downloaded YOLO .pt files into Drive cache
        for pt in WORK_DIR.glob("*.pt"):
            dst_pt = DRIVE_CACHE / pt.name
            if not dst_pt.exists():
                shutil.copy2(pt, dst_pt)

        elapsed = time.perf_counter() - t0
        print(f"Saved to {{ANALYTICS_DIR}}: {{', '.join(copied)}} ({{elapsed:.1f}}s)", flush=True)
        if hl_file:
            print(f"Saved highlight to {{HIGHLIGHTS_DIR / hl_file}}", flush=True)
        results.append({{
            "video": vname,
            "status": "ok",
            "elapsed_s": round(elapsed, 1),
            "files": copied,
            "highlight_file": hl_file,
        }})
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        print(f"ERROR processing {{vname}}: {{exc}}", flush=True)
        results.append({{"video": vname, "status": "error", "elapsed_s": round(elapsed, 1), "error": str(exc)}})
    finally:
        local_v.unlink(missing_ok=True)
        shutil.rmtree(local_out, ignore_errors=True)

summary_payload = {{"analytics_dir": str(ANALYTICS_DIR), "results": results}}
if CFG.get("generate_highlights"):
    summary_payload["highlights_dir"] = str(HIGHLIGHTS_DIR)
print("GOODMINTON_BATCH_SUMMARY:" + json.dumps(summary_payload), flush=True)
"""


def _run_remote_script(
    colab_bin: str,
    auth: str,
    session: str,
    script_source: str,
    stream: bool = True,
    max_retries: int = 4,
    retry_delay_s: float = 3.0,
) -> tuple[int, str]:
    """Write `script_source` to a temporary .py file and execute it on the Colab session."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script_source)
        script_path = Path(tf.name)

    cmd = [colab_bin, "--auth", auth, "exec", "-s", session, "--timeout", "0", "-f", str(script_path)]
    try:
        rc = 1
        combined = ""
        for attempt in range(1, max(1, max_retries) + 1):
            lines: list[str] = []
            conn_lost = False
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                lines.append(line)
                if stream:
                    typer.echo(line, nl=False)
                if "RuntimeError: Connection was lost." in line:
                    # colab-cli leaks a non-daemon websocket thread on startup disconnect,
                    # keeping stdout open indefinitely until the child process is terminated.
                    conn_lost = True
                    break

            if conn_lost:
                if hasattr(proc.stdout, "close"):
                    proc.stdout.close()
                if hasattr(proc, "terminate"):
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        if hasattr(proc, "kill"):
                            proc.kill()
                        proc.wait()
                else:
                    proc.wait()
                rc = proc.returncode if getattr(proc, "returncode", None) not in (None, 0) else 1
            else:
                rc = proc.wait()

            combined = "".join(lines)
            if (
                conn_lost or (rc != 0 and any(tok in combined for tok in _TRANSIENT_EXEC_ERRORS))
            ) and attempt < max_retries:
                typer.echo(
                    f"[colab] Transient network error during remote exec; retrying ({attempt}/{max_retries - 1})...",
                    err=True,
                )
                time.sleep(retry_delay_s * attempt)
                continue
            return rc, combined
        return rc, combined
    finally:
        script_path.unlink(missing_ok=True)


def _upload_to_vm(
    colab_bin: str,
    auth: str,
    session: str,
    local_path: Path,
    remote_path: str,
    max_retries: int = 3,
    retry_delay_s: float = 3.0,
) -> subprocess.CompletedProcess[str]:
    """Upload a local file to the Colab VM with exponential-ish retry backoff."""
    cmd = [colab_bin, "--auth", auth, "upload", "-s", session, str(local_path), remote_path]
    proc: subprocess.CompletedProcess[str] | None = None
    for attempt in range(1, max(1, max_retries) + 1):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 or attempt >= max_retries:
            return proc
        typer.echo(
            f"[colab] Transient upload failure for {local_path.name}; retrying ({attempt}/{max_retries - 1})...",
            err=True,
        )
        time.sleep(retry_delay_s * attempt)
    assert proc is not None
    return proc


def _extract_sentinel_json(output: str, prefix: str) -> dict | None:
    for line in reversed(output.splitlines()):
        if prefix in line:
            raw = line.split(prefix, 1)[1].strip()
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                continue
    return None


def _provision_vm(
    colab_bin: str,
    auth: str,
    session: str,
    spec: GpuSpec,
    high_mem: bool,
) -> tuple[bool, str]:
    cmd = [colab_bin, "--auth", auth, "new", "-s", session]
    if spec.name.upper() != "CPU":
        cmd.extend(["--gpu", spec.name.upper()])
        if high_mem:
            cmd.append("--high-mem")
    elif high_mem:
        cmd.append("--high-mem")

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    combined = f"{proc.stdout or ''}\n{proc.stderr or ''}".strip()
    return proc.returncode == 0, combined


def _stop_vm(colab_bin: str, auth: str, session: str) -> None:
    subprocess.run(
        [colab_bin, "--auth", auth, "stop", "-s", session],
        capture_output=True,
        text=True,
        check=False,
    )


def _check_drive_mounted(colab_bin: str, auth: str, session: str) -> bool:
    """Verify `/content/drive/MyDrive` is actually mounted on the remote VM."""
    script = (
        "from pathlib import Path\n"
        'print("GOODMINTON_DRIVE_MOUNTED:" + ("1" if Path("/content/drive/MyDrive").is_dir() else "0"), flush=True)\n'
    )
    rc, raw = _run_remote_script(colab_bin, auth, session, script, stream=False)
    if rc != 0:
        return False
    for line in reversed(raw.splitlines()):
        if "GOODMINTON_DRIVE_MOUNTED:" in line:
            return line.split("GOODMINTON_DRIVE_MOUNTED:", 1)[1].strip() == "1"
    return False


def run_colab_batch(
    drive_folder: str | None = None,
    gpu: str | None = None,
    high_mem: bool = False,
    auth: str = "oauth2",
    session: str | None = None,
    batch_size: int | None = None,
    render_video: bool = True,
    enable_pose: bool = True,
    sample_fps: float | None = 25.0,
    court_alpha: float = 0.18,
    export_playtime: bool = False,
    match_type: str = "auto",
    highlights: bool | None = None,
    highlights_only: bool = False,
    render_only: bool = False,
    highlight_score: bool = False,
    highlight_minimap: bool = False,
    highlight_overlays: bool = False,
    highlight_pad_s: float = 0.0,
    calibrations_dir: Path | None = Path("outputs/calibrations"),
    overwrite: bool = False,
    keep_vm: bool = False,
    reuse_session: bool = False,
    assume_yes: bool = False,
    list_vms_only: bool = False,
    repo_root: Path | None = None,
    prompt_fn: Callable[[str, str | None], str] | None = None,
    confirm_fn: Callable[[str, bool], bool] | None = None,
) -> dict:
    """Interactive end-to-end launcher for batch Goodminton analysis on a Colab GPU VM."""
    colab_bin = resolve_colab_bin()
    usage = fetch_colab_usage(colab_bin, auth=auth)
    typer.echo(format_vm_table(usage))

    if list_vms_only:
        return {"listed_only": True, "usage": usage}

    if not drive_folder:
        raise typer.BadParameter("DRIVE_FOLDER is required unless --list-vms is passed.")
    if reuse_session and not session:
        raise typer.BadParameter("--session is required when --reuse-session is set.")
    if highlights_only and render_only:
        raise typer.BadParameter("--highlights-only and --render-only cannot be used together.")

    ask_text = prompt_fn or (lambda msg, default=None: typer.prompt(msg, default=default))
    ask_confirm = confirm_fn or (lambda msg, default=True: typer.confirm(msg, default=default))

    folder_spec = parse_drive_folder_input(drive_folder)
    if folder_spec.folder_id and not folder_spec.hint_name:
        hint = fetch_public_drive_folder_name(folder_spec.folder_id)
        if hint:
            folder_spec = DriveFolderSpec(
                raw=folder_spec.raw,
                folder_id=folder_spec.folder_id,
                explicit_path=folder_spec.explicit_path,
                hint_name=hint,
            )
            typer.echo(f"\nDetected Drive folder title: {hint} (id={folder_spec.folder_id})")
        else:
            typer.echo(
                f"\nDrive folder ID: {folder_spec.folder_id} "
                "(private/not publicly titled; will locate or prompt after Drive mount)."
            )

    chosen_gpu_name = gpu
    if not chosen_gpu_name:
        if assume_yes:
            chosen_gpu_name = "L4"
        else:
            chosen_gpu_name = ask_text(
                "\nSelect VM shape (L4 / T4 / G4 / A100 / H100 / CPU)",
                "L4",
            )
    spec = get_vm_spec(chosen_gpu_name)
    session_name = session or f"goodminton-{int(time.time())}"

    if reuse_session:
        typer.echo(f"\n[1/5] Reusing existing Colab VM session ({session_name})...")
    else:
        typer.echo(f"\n[1/5] Provisioning Colab VM ({spec.name}, session={session_name})...")
        while True:
            ok, msg = _provision_vm(colab_bin, auth, session_name, spec, high_mem=high_mem)
            if ok:
                break
            typer.echo(f"Provisioning {spec.name} failed:\n{msg}", err=True)
            if assume_yes:
                raise RuntimeError(f"Failed to provision Colab {spec.name} VM.")
            if not ask_confirm("Try another VM shape (e.g. T4)?", True):
                raise typer.Exit(code=1)
            alt_name = ask_text("Select fallback VM shape (T4 / L4 / G4 / A100 / H100 / CPU)", "T4")
            spec = get_vm_spec(alt_name)

    vm_active = True
    try:
        if reuse_session and _check_drive_mounted(colab_bin, auth, session_name):
            typer.echo("\n[2/5] Google Drive already mounted at /content/drive.")
        else:
            typer.echo(
                "\n[2/5] Mounting Google Drive on VM (approve the Google sign-in prompt in your browser if asked)..."
            )
            while True:
                dm_proc = subprocess.run(
                    [colab_bin, "--auth", auth, "drivemount", "-s", session_name, "/content/drive"],
                    check=False,
                )
                if dm_proc.returncode == 0 and _check_drive_mounted(colab_bin, auth, session_name):
                    break
                typer.echo(
                    "\nGoogle Drive mount failed (/content/drive/MyDrive is not mounted).\n"
                    "Make sure you selected the same Google account shown by `colab --auth="
                    f"{auth} whoami` in the browser and clicked Allow before pressing Enter.\n"
                    "(If `--auth adc` hits HTTP 401, use `--auth oauth2`, which is now the default.)",
                    err=True,
                )
                if assume_yes:
                    raise RuntimeError("Google Drive mount failed.")
                if not ask_confirm("Retry mounting Google Drive on this VM?", True):
                    raise typer.Exit(code=1)

        typer.echo("\n[3/5] Scanning Drive folder for videos & checking existing analytics...")
        probe_out = None
        cur_explicit = folder_spec.explicit_path
        cur_hint = folder_spec.hint_name
        while True:
            rc_probe, raw_probe = _run_remote_script(
                colab_bin,
                auth,
                session_name,
                _build_probe_script(
                    cur_explicit,
                    cur_hint,
                    render_video=render_video,
                    overwrite=overwrite,
                    highlights=highlights,
                    highlights_only=highlights_only,
                    render_only=render_only,
                ),
                stream=False,
            )
            probe_out = _extract_sentinel_json(raw_probe, "GOODMINTON_PROBE_JSON:")
            if rc_probe != 0 or probe_out is None:
                raise RuntimeError(f"Failed to probe Drive folder on VM:\n{raw_probe}")
            if probe_out.get("found"):
                break
            top_dirs = probe_out.get("top_dirs", [])
            typer.echo("\nCould not automatically locate that folder inside mounted Google Drive.")
            if top_dirs:
                typer.echo("Top-level folders visible under MyDrive / Shareddrives:")
                for td in top_dirs:
                    typer.echo(f"  - {td}")
            if assume_yes:
                raise RuntimeError(f"Drive folder not found under /content/drive: {drive_folder}")
            manual_path = ask_text(
                "Enter folder path inside Drive (e.g. 'Badminton Matches 2026' or '/content/drive/MyDrive/...')",
                cur_hint,
            )
            parsed_manual = parse_drive_folder_input(manual_path)
            cur_explicit = parsed_manual.explicit_path
            cur_hint = None if cur_explicit else manual_path.strip()

        resolved_folder = probe_out["resolved_path"]
        typer.echo(f"Resolved Drive folder: {resolved_folder} (VM GPU: {probe_out.get('gpu', 'unknown')})")

        videos = [VideoProbeInfo(**v) for v in probe_out.get("videos", [])]
        if not videos:
            typer.echo("No video files (.mp4/.mov/.mkv/.avi >= 5 MB) found in this folder.")
            return {"resolved_path": resolved_folder, "videos": [], "ran": False}

        eff_highlights = (
            False
            if render_only
            else (
                True
                if highlights_only
                else ((len(videos) > 1) if highlights is None else bool(highlights))
            )
        )
        video_game_numbers = {
            v.name: (v.game_number if v.game_number > 0 else idx)
            for idx, v in enumerate(videos, start=1)
        }
        highlight_only_videos = [v.name for v in videos if not v.skip and v.highlight_only]
        render_only_videos = [v.name for v in videos if not v.skip and v.render_only]
        to_run_videos = [v.name for v in videos if not v.skip]
        all_highlight_only = bool(to_run_videos) and all(v.highlight_only for v in videos if not v.skip)
        all_render_only = bool(to_run_videos) and all(v.render_only for v in videos if not v.skip)
        all_lightweight = all_highlight_only or all_render_only

        live_usage = fetch_colab_usage(colab_bin, auth=auth)
        live_rate = live_usage.rate_cu_per_hr if live_usage else None
        balance = live_usage.balance_cu if live_usage else (usage.balance_cu if usage else None)

        est = estimate_batch_cost(
            videos,
            spec,
            live_cu_per_hr=live_rate,
            render_video=render_video,
            sample_fps=sample_fps,
            enable_pose=enable_pose,
            setup_overhead_s=45.0 if all_lightweight else 150.0,
            generate_highlights=eff_highlights,
        )
        typer.echo("\n" + format_cost_table(est, balance_cu=balance))

        if not to_run_videos:
            if render_only:
                done_msg = "analytics/ (annotated MP4s already present, or missing analytics JSON)"
            elif highlights_only:
                done_msg = "highlights/ (or missing analytics JSON)"
            else:
                done_msg = "analytics/ and highlights/" if eff_highlights else "analytics/"
            typer.echo(f"\nAll videos already have outputs in {done_msg} (pass --overwrite to re-run).")
            return {"resolved_path": resolved_folder, "videos": videos, "ran": False}

        if not assume_yes and not ask_confirm("\nProceed with analysis on Colab VM?", True):
            typer.echo("Aborted before running analysis. Stopping VM...")
            return {"resolved_path": resolved_folder, "videos": videos, "ran": False}

        eff_root = repo_root or Path(__file__).resolve().parents[2]
        eff_batch = batch_size if batch_size is not None else spec.batch_size
        eff_device = "cpu" if spec.name.upper() == "CPU" else "cuda"

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            repo_zip = build_repo_zip(eff_root, tmp_path / "goodminton_src.zip")
            typer.echo(f"\n[4/5] Uploading Goodminton source ({repo_zip.stat().st_size / 1024:.0f} KB) & installing on VM...")
            up_proc = _upload_to_vm(
                colab_bin,
                auth,
                session_name,
                repo_zip,
                "/content/goodminton_src.zip",
            )
            if up_proc.returncode != 0:
                raise RuntimeError(f"Failed to upload source zip: {up_proc.stderr or up_proc.stdout}")

            has_local_cals_zip = False
            if calibrations_dir is not None and calibrations_dir.is_dir():
                matching_cals = [
                    calibrations_dir / f"{v.stem}.json"
                    for v in videos
                    if not v.skip and not v.highlight_only and not v.render_only and (calibrations_dir / f"{v.stem}.json").is_file()
                ]
                if matching_cals:
                    cals_zip = tmp_path / "local_calibrations.zip"
                    with zipfile.ZipFile(cals_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                        for cp in matching_cals:
                            zf.write(cp, arcname=cp.name)
                    up_cal = _upload_to_vm(
                        colab_bin,
                        auth,
                        session_name,
                        cals_zip,
                        "/content/local_calibrations.zip",
                    )
                    if up_cal.returncode == 0:
                        has_local_cals_zip = True
                        typer.echo(f"Uploaded {len(matching_cals)} local calibration file(s) from {calibrations_dir}.")

        time.sleep(2.0)
        rc_setup, setup_out = _run_remote_script(
            colab_bin,
            auth,
            session_name,
            _build_setup_script(use_gpu=(eff_device == "cuda"), lightweight=all_lightweight),
            stream=True,
        )
        if rc_setup != 0 or "GOODMINTON_SETUP_OK" not in setup_out:
            raise RuntimeError(f"Remote setup failed (exit code {rc_setup})")

        if all_render_only:
            typer.echo(
                f"\n[5/5] Re-rendering annotated videos for {len(to_run_videos)} video(s) from existing analytics -> {resolved_folder}/analytics/ ..."
            )
        elif all_highlight_only:
            typer.echo(
                f"\n[5/5] Generating highlights for {len(to_run_videos)} video(s) from existing analytics -> {resolved_folder}/highlights/ ..."
            )
        else:
            dest_msg = f"{resolved_folder}/analytics/ + highlights/" if eff_highlights else f"{resolved_folder}/analytics/"
            typer.echo(f"\n[5/5] Running analysis on {len(to_run_videos)} video(s) -> {dest_msg} ...")
        rc_run, run_out = _run_remote_script(
            colab_bin,
            auth,
            session_name,
            _build_batch_analyze_script(
                folder_path=resolved_folder,
                video_names=to_run_videos,
                device=eff_device,
                batch_size=eff_batch,
                render_video=render_video,
                enable_pose=enable_pose,
                sample_fps=sample_fps,
                court_alpha=court_alpha,
                export_playtime=export_playtime,
                has_local_cals_zip=has_local_cals_zip,
                generate_highlights=eff_highlights,
                highlight_score=highlight_score,
                highlight_minimap=highlight_minimap,
                highlight_overlays=highlight_overlays,
                highlight_pad_s=highlight_pad_s,
                video_game_numbers=video_game_numbers,
                highlight_only_videos=highlight_only_videos,
                render_only_videos=render_only_videos,
                match_type=match_type,
                overwrite=overwrite,
            ),
            stream=True,
        )
        summary = _extract_sentinel_json(run_out, "GOODMINTON_BATCH_SUMMARY:")
        if rc_run != 0 or summary is None:
            raise RuntimeError(f"Remote batch analysis failed (exit code {rc_run})")
        return {
            "resolved_path": resolved_folder,
            "videos": videos,
            "ran": True,
            "summary": summary,
        }
    finally:
        if vm_active and not keep_vm:
            typer.echo(f"\nReleasing Colab VM (session={session_name})...")
            _stop_vm(colab_bin, auth, session_name)
            post_usage = fetch_colab_usage(colab_bin, auth=auth)
            if post_usage is not None:
                typer.echo(
                    f"VM stopped. Remaining balance: {post_usage.balance_cu:.2f} CUs "
                    f"(active assignments: {post_usage.active_assignments})."
                )
        elif vm_active and keep_vm:
            typer.echo(f"\nKeeping Colab VM alive as requested (--keep-vm): colab stop -s {session_name}")
