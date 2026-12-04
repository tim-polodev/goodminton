"""CPU-only unit tests for runtime hardware selection, pose skipping, encoder probing, and Colab notebook validity."""

from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from goodminton.players.detector import YoloPosePlayerDetector
from goodminton.shuttle.tracker import _select_onnx_providers
from goodminton.viz import renderer
from tests.test_calibration import make_synthetic_rear_camera_cal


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


def test_yolo_detector_skips_pose_and_sets_half_for_cuda(monkeypatch) -> None:
    det_cuda = YoloPosePlayerDetector(device="cuda", enable_pose=False)
    assert det_cuda.use_half is True
    assert YoloPosePlayerDetector(device="mps", enable_pose=False).use_half is False
    assert YoloPosePlayerDetector(device="cpu", enable_pose=False).use_half is False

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
