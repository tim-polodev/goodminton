"""CPU-only unit tests for runtime hardware selection, pose skipping, encoder probing, and Colab notebook validity."""

from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from typer.testing import CliRunner

from goodminton import cli
from goodminton.core.config import PipelineConfig
from goodminton.core.types import (
    FramePlayers,
    MatchAnalysis,
    PlayerDetection,
    ShuttlePoint,
    VideoMetadata,
)
from goodminton.players.detector import YoloPosePlayerDetector
from goodminton.shuttle.tracker import _select_onnx_providers
from goodminton.video.reader import probe_video, read_frame_at, resolve_effective_fps
from goodminton.viz import renderer
from tests.test_calibration import make_synthetic_rear_camera_cal
from tests.test_heatmap import _make_sample_analysis


def test_select_onnx_providers_priority_and_overrides() -> None:
    both = ["CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"]
    assert _select_onnx_providers(both, "auto") == [
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        ["CoreMLExecutionProvider", "CPUExecutionProvider"],
        ["CPUExecutionProvider"],
    ]
    assert _select_onnx_providers(both, "cuda") == [
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        ["CPUExecutionProvider"],
    ]
    assert _select_onnx_providers(both, "mps") == [
        ["CoreMLExecutionProvider", "CPUExecutionProvider"],
        ["CPUExecutionProvider"],
    ]
    assert _select_onnx_providers(both, "cpu") == [["CPUExecutionProvider"]]
    assert _select_onnx_providers(["CPUExecutionProvider"], "cuda") == [
        ["CPUExecutionProvider"]
    ]


class _FakeBoxes:
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray) -> None:
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
        self.conf = torch.tensor(conf, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])


class _FakeYoloModel:
    def __init__(self, calls: list[dict]) -> None:
        self.calls = calls

    def predict(self, imgs, **kwargs):
        self.calls.append({"n": len(imgs), **kwargs})
        results = []
        for img in imgs:
            h, w = img.shape[:2]
            xyxy = np.array([[w * 0.35, h * 0.45, w * 0.55, h * 0.85]], dtype=np.float32)
            conf = np.array([0.85], dtype=np.float32)
            results.append(SimpleNamespace(boxes=_FakeBoxes(xyxy, conf), keypoints=None))
        return results


def test_yolo_detector_defaults_to_fp32_and_pose_enabled(monkeypatch) -> None:
    det_cuda = YoloPosePlayerDetector(device="cuda")
    assert det_cuda.use_half is False
    assert det_cuda.enable_pose is True
    assert YoloPosePlayerDetector(device="mps").use_half is False
    assert YoloPosePlayerDetector(device="cpu").use_half is False

    det_calls: list[dict] = []
    pose_calls: list[dict] = []
    det_model = _FakeYoloModel(det_calls)
    pose_model = _FakeYoloModel(pose_calls)

    def _fake_ensure_models(self):
        return det_model, (pose_model if self.enable_pose else None)

    monkeypatch.setattr(YoloPosePlayerDetector, "_ensure_models", _fake_ensure_models)

    cal = make_synthetic_rear_camera_cal()
    frame = np.zeros((cal.image_height, cal.image_width, 3), dtype=np.uint8)
    out = det_cuda.detect_batch([frame], [0], [0.0], cal)

    assert len(out) == 1
    assert len(out[0]) >= 1
    assert len(det_calls) == 2
    assert len(pose_calls) == 1
    assert all("half" not in c for c in det_calls)
    assert all("half" not in c for c in pose_calls)

    det_fast = YoloPosePlayerDetector(device="cuda", enable_pose=False, use_half=True)
    det_calls.clear()
    pose_calls.clear()
    det_fast.detect_batch([frame], [0], [0.0], cal)
    assert len(det_calls) == 2
    assert all(c["half"] is True for c in det_calls)
    assert pose_calls == []


def test_select_video_encoder_args_nvenc_and_fallback(monkeypatch) -> None:
    def _fake_enc_list(enc_text: str):
        def _run(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 0, stdout=enc_text, stderr="")

        return _run

    monkeypatch.setattr(renderer.subprocess, "run", _fake_enc_list(" V..... h264_videotoolbox \n"))
    assert renderer._select_video_encoder_args("auto")[1] == "h264_videotoolbox"

    monkeypatch.setattr(renderer.subprocess, "run", _fake_enc_list(" V..... h264_nvenc \n"))
    monkeypatch.setattr(renderer, "_nvenc_is_usable", lambda: True)
    assert renderer._select_video_encoder_args("auto")[1] == "h264_nvenc"
    assert renderer._select_video_encoder_args("nvenc")[1] == "h264_nvenc"

    # Graceful fallback to libx264 when h264_nvenc appears in -encoders but probe fails
    monkeypatch.setattr(renderer, "_nvenc_is_usable", lambda: False)
    assert renderer._select_video_encoder_args("auto")[1] == "libx264"
    assert renderer._select_video_encoder_args("nvenc")[1] == "libx264"


def test_colab_notebook_is_valid_nbformat_and_python() -> None:
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "colab_analyze.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 7

    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 7
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"colab_analyze_cell_{idx + 1}.py")


def test_render_cli_updates_names_and_generates_heatmap(tmp_path: Path, monkeypatch) -> None:
    analysis = _make_sample_analysis()
    json_path = tmp_path / "match_analysis.json"
    json_path.write_text(analysis.model_dump_json(), encoding="utf-8")
    video_path = tmp_path / "game.mp4"
    video_path.write_bytes(b"fake")

    recorded: dict = {}

    def _fake_render_annotated_video(vpath, out_mp4, an, **kwargs):
        recorded["kwargs"] = kwargs
        recorded["out_mp4"] = Path(out_mp4)
        Path(out_mp4).write_bytes(b"mp4")
        return Path(out_mp4)

    monkeypatch.setattr(cli, "render_annotated_video", _fake_render_annotated_video)

    runner = CliRunner()
    res = runner.invoke(
        cli.app,
        ["render", str(video_path), str(json_path), "--far1", "Carol", "--far2", "Dave"],
    )
    assert res.exit_code == 0, res.output

    updated = MatchAnalysis.model_validate_json(json_path.read_text(encoding="utf-8"))
    assert updated.player_names["Far-1"] == "Carol"
    assert updated.player_names["Far-2"] == "Dave"
    assert (tmp_path / "heatmap.png").exists()
    assert (tmp_path / "annotated.mp4").exists()
    assert recorded["kwargs"]["player_names"]["Far-1"] == "Carol"
    assert recorded["kwargs"]["player_names"]["Far-2"] == "Dave"
    assert recorded["kwargs"]["show_minimap_shuttle"] is False


def test_default_sample_fps_25_and_resolve_effective_fps() -> None:
    assert PipelineConfig().sample_fps == 25.0

    # Higher source FPS is capped at 25.0
    assert resolve_effective_fps(50.0, 25.0) == (25.0, True)
    assert resolve_effective_fps(30.0, 25.0) == (25.0, True)
    # Equal, near-equal (VFR jitter), or lower source FPS keeps native FPS
    assert resolve_effective_fps(25.0, 25.0) == (25.0, False)
    assert resolve_effective_fps(25.02, 25.0) == (25.02, False)
    assert resolve_effective_fps(24.0, 25.0) == (24.0, False)
    assert resolve_effective_fps(15.0, 25.0) == (15.0, False)
    # Explicit disable (None or 0) or custom lower rate
    assert resolve_effective_fps(50.0, None) == (50.0, False)
    assert resolve_effective_fps(50.0, 0.0) == (50.0, False)
    assert resolve_effective_fps(50.0, 10.0) == (10.0, True)


def test_analyze_cli_sample_fps_default_and_overrides(tmp_path: Path, monkeypatch) -> None:
    video_path = tmp_path / "game.mp4"
    video_path.write_bytes(b"fake")
    captured_cfgs: list[PipelineConfig] = []

    def _fake_run_analysis(**kwargs):
        captured_cfgs.append(kwargs["config"])
        return _make_sample_analysis()

    monkeypatch.setattr(cli, "run_analysis", _fake_run_analysis)
    runner = CliRunner()

    res_default = runner.invoke(cli.app, ["analyze", str(video_path), "-o", str(tmp_path / "out1")])
    assert res_default.exit_code == 0, res_default.output
    assert captured_cfgs[-1].sample_fps == 25.0

    res_native = runner.invoke(
        cli.app, ["analyze", str(video_path), "-o", str(tmp_path / "out2"), "--sample-fps", "0"]
    )
    assert res_native.exit_code == 0, res_native.output
    assert captured_cfgs[-1].sample_fps is None

    res_ten = runner.invoke(
        cli.app, ["analyze", str(video_path), "-o", str(tmp_path / "out3"), "--sample-fps", "10"]
    )
    assert res_ten.exit_code == 0, res_ten.output
    assert captured_cfgs[-1].sample_fps == 10.0


def test_render_annotated_video_aligns_overlays_by_timestamp_with_fps_mismatch(tmp_path: Path) -> None:
    src_mp4 = tmp_path / "src_30fps.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=#182430:s=1280x720:r=30:d=2.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src_mp4),
        ],
        check=True,
    )
    meta = probe_video(src_mp4)
    cal = make_synthetic_rear_camera_cal()

    # Sampled analysis at 10 fps (20 entries, frame_idx 0..19) across a 2.0s 30 fps source (60 native frames).
    frame_players: list[FramePlayers] = []
    shuttle_track: list[ShuttlePoint] = []
    for i in range(20):
        ts = round(i * 0.1, 4)
        right_half = ts >= 1.0
        bbox = (760.0, 380.0, 840.0, 560.0) if right_half else (180.0, 380.0, 260.0, 560.0)
        cxy = (4.6, 3.0) if right_half else (1.5, 3.0)
        frame_players.append(
            FramePlayers(
                frame_idx=i,
                timestamp_s=ts,
                players=[
                    PlayerDetection(
                        track_id=1,
                        bbox_xyxy=bbox,
                        confidence=0.9,
                        court_xy=cxy,
                        team="near",
                        slot_label="Near-1",
                        speed_mps=1.5,
                    )
                ],
            )
        )
        shuttle_track.append(
            ShuttlePoint(
                frame_idx=i,
                timestamp_s=ts,
                x=float(200.0 + 400.0 * ts),
                y=240.0,
                confidence=0.9,
                visible=True,
            )
        )

    analysis = MatchAnalysis(
        video=VideoMetadata.model_validate(meta.model_dump()),
        calibration=cal,
        rally_count=0,
        final_score_near=0,
        final_score_far=0,
        frame_players=frame_players,
        shuttle_track=shuttle_track,
    )

    full_mp4 = tmp_path / "full_annotated.mp4"
    renderer.render_annotated_video(
        src_mp4,
        full_mp4,
        analysis,
        start_s=0.0,
        duration_s=None,
        video_encoder="libx264",
        court_overlay_alpha=0.0,
        show_playtime_hud=False,
        verbose=False,
    )
    # t=1.8s is native frame 54 (> len(frame_players)=20); must still render right-side player + shuttle at x=920.
    full_meta = probe_video(full_mp4)
    frame_18 = read_frame_at(full_mp4, time_s=1.8, metadata=full_meta)
    assert frame_18[360:565, 755:880].max() > 130
    assert frame_18[230:250, 910:930].max() > 180
    assert frame_18[360:565, 175:300].max() < 80

    # Sub-clip starting at start_s=1.0s must align overlays to source t=1.0..2.0s (not t=0.0..1.0s).
    sub_mp4 = tmp_path / "sub_annotated.mp4"
    renderer.render_annotated_video(
        src_mp4,
        sub_mp4,
        analysis,
        start_s=1.0,
        duration_s=1.0,
        video_encoder="libx264",
        court_overlay_alpha=0.0,
        show_playtime_hud=False,
        verbose=False,
    )
    sub_meta = probe_video(sub_mp4)
    sub_frame = read_frame_at(sub_mp4, time_s=0.8, metadata=sub_meta)  # source t=1.8s
    assert sub_frame[360:565, 755:880].max() > 130
    assert sub_frame[230:250, 910:930].max() > 180
    assert sub_frame[360:565, 175:300].max() < 80

