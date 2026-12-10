"""Tests for the Colab batch orchestrator, Drive parsing, cost estimation, and CLI lifecycle."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from goodminton import colab_runner as cr


def test_parse_drive_folder_input_variants() -> None:
    u1 = cr.parse_drive_folder_input(
        "https://drive.google.com/drive/folders/1EXAMPLE_DRIVE_FOLDER_ID_00000001"
    )
    assert u1.folder_id == "1EXAMPLE_DRIVE_FOLDER_ID_00000001"
    assert u1.explicit_path is None

    u2 = cr.parse_drive_folder_input(
        "https://drive.google.com/drive/u/0/folders/1EXAMPLE_DRIVE_FOLDER_ID_00000001?usp=sharing"
    )
    assert u2.folder_id == "1EXAMPLE_DRIVE_FOLDER_ID_00000001"

    b1 = cr.parse_drive_folder_input("1EXAMPLE_DRIVE_FOLDER_ID_00000001")
    assert b1.folder_id == "1EXAMPLE_DRIVE_FOLDER_ID_00000001"

    p1 = cr.parse_drive_folder_input("/content/drive/MyDrive/Badminton Matches 2026/")
    assert p1.explicit_path == "/content/drive/MyDrive/Badminton Matches 2026"

    r1 = cr.parse_drive_folder_input("Badminton Matches 2026")
    assert r1.explicit_path == "/content/drive/MyDrive/Badminton Matches 2026"


def test_parse_colab_usage_with_update_banner() -> None:
    sample = """
[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)
[colab] Run 'colab update' to update.

Current balance: 1446.15 compute units
Usage rate: 2.53/hr
Active assignments: 1
"""
    usage = cr.parse_colab_usage(sample)
    assert usage.balance_cu == pytest.approx(1446.15)
    assert usage.rate_cu_per_hr == pytest.approx(2.53)
    assert usage.active_assignments == 1


def test_estimate_batch_cost_scaling_skip_and_live_rate() -> None:
    videos = [
        cr.VideoProbeInfo(
            name="set1.mp4",
            stem="set1",
            path="/content/drive/MyDrive/match/set1.mp4",
            size_bytes=2_000_000_000,
            width=1920,
            height=1080,
            fps=50.0,
            duration_s=600.0,
            nb_frames=30000,
            skip=False,
        ),
        cr.VideoProbeInfo(
            name="set2.mp4",
            stem="set2",
            path="/content/drive/MyDrive/match/set2.mp4",
            size_bytes=1_500_000_000,
            width=1920,
            height=1080,
            fps=50.0,
            duration_s=500.0,
            nb_frames=25000,
            skip=True,
            skip_reason="already in analytics/",
        ),
    ]
    l4 = cr.get_vm_spec("L4")
    t4 = cr.get_vm_spec("T4")

    est_l4 = cr.estimate_batch_cost(videos, l4, live_cu_per_hr=2.60, render_video=True)
    assert est_l4.rate_source == "live"
    assert est_l4.cu_per_hr == pytest.approx(2.60)
    assert est_l4.items[1].est_cu == 0.0
    assert est_l4.items[0].est_cu > 0.0
    assert est_l4.low_cu < est_l4.total_cu < est_l4.high_cu

    est_no_render = cr.estimate_batch_cost(
        videos, l4, live_cu_per_hr=2.60, render_video=False, sample_fps=25.0
    )
    assert est_no_render.total_cu < est_l4.total_cu

    est_t4 = cr.estimate_batch_cost(videos, t4, live_cu_per_hr=None, render_video=True)
    assert est_t4.rate_source == "estimated"
    assert est_t4.total_runtime_s > est_l4.total_runtime_s

    table = cr.format_cost_table(est_l4, balance_cu=1446.15)
    assert "set1.mp4" in table
    assert "SKIP" in table
    assert "1446.15 CUs" in table


def test_build_repo_zip_excludes_heavy_artifacts(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src" / "goodminton" / "__pycache__").mkdir(parents=True)
    (repo / ".venv" / "lib").mkdir(parents=True)
    (repo / "sample_videos").mkdir(parents=True)
    (repo / "outputs").mkdir(parents=True)

    (repo / "pyproject.toml").write_text("[project]\nname='goodminton'\nreadme='README.md'\n", encoding="utf-8")
    (repo / "README.md").write_text("# Goodminton\n", encoding="utf-8")
    (repo / "LICENSE").write_text("AGPL-3.0\n", encoding="utf-8")
    (repo / "src" / "goodminton" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "goodminton" / "__pycache__" / "x.pyc").write_bytes(b"123")
    (repo / ".venv" / "lib" / "junk.py").write_text("x=1", encoding="utf-8")
    (repo / "sample_videos" / "m.mp4").write_bytes(b"video")
    (repo / "yolo11m.pt").write_bytes(b"weights")

    out_zip = cr.build_repo_zip(repo, tmp_path / "out.zip")
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
    assert "pyproject.toml" in names
    assert "README.md" in names
    assert "LICENSE" in names
    assert "src/goodminton/__init__.py" in names
    assert not any("__pycache__" in n or ".venv" in n or "sample_videos" in n or n.endswith(".pt") for n in names)


def _make_fake_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "fake_repo"
    (repo / "src" / "goodminton").mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\nname='goodminton'\n", encoding="utf-8")
    (repo / "README.md").write_text("# Goodminton\n", encoding="utf-8")
    (repo / "src" / "goodminton" / "__init__.py").write_text("", encoding="utf-8")
    return repo


def _mock_colab_env(
    monkeypatch: pytest.MonkeyPatch,
    probe_payload: dict,
    fail_on_analyze: bool = False,
    fail_setup_with_rc0: bool = False,
    drive_mounted: bool = True,
) -> list[list[str]]:
    calls: list[list[str]] = []
    monkeypatch.setattr(cr, "resolve_colab_bin", lambda: "/usr/local/bin/colab")
    monkeypatch.setattr(cr, "fetch_public_drive_folder_name", lambda fid: "Badminton Matches 2026")

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        sub = cmd[3] if len(cmd) > 3 else ""
        if sub == "usage":
            rate = "2.50" if any("new" in c for c in calls) and not any("stop" in c for c in calls) else "0.00"
            return SimpleNamespace(
                returncode=0,
                stdout=f"Current balance: 1446.15 compute units\nUsage rate: {rate}/hr\nActive assignments: 0\n",
                stderr="",
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            calls.append(list(cmd))
            script_path = Path(cmd[cmd.index("-f") + 1])
            script_text = script_path.read_text(encoding="utf-8")
            if "GOODMINTON_DRIVE_MOUNTED:" in script_text:
                self._lines = [f"GOODMINTON_DRIVE_MOUNTED:{'1' if drive_mounted else '0'}\n"]
                self._rc = 0
            elif "GOODMINTON_PROBE_JSON:" in script_text:
                self._lines = ["GOODMINTON_PROBE_JSON:" + json.dumps(probe_payload) + "\n"]
                self._rc = 0
            elif "GOODMINTON_BATCH_SUMMARY:" in script_text:
                if fail_on_analyze:
                    self._lines = ["ERROR: simulated GPU crash\n"]
                    self._rc = 1
                else:
                    summary = {"analytics_dir": "/content/drive/MyDrive/Badminton Matches 2026/analytics", "results": [{"video": "set1.mp4", "status": "ok"}]}
                    self._lines = ["GOODMINTON_BATCH_SUMMARY:" + json.dumps(summary) + "\n"]
                    self._rc = 0
            else:
                if fail_setup_with_rc0:
                    self._lines = ["RuntimeError: Setup command failed (1)\n"]
                    self._rc = 0
                else:
                    self._lines = ["PyTorch CUDA : True (NVIDIA L4)\n", "GOODMINTON_SETUP_OK\n"]
                    self._rc = 0
            self.stdout = iter(self._lines)

        def wait(self) -> int:
            return self._rc

    monkeypatch.setattr(cr.subprocess, "run", fake_run)
    monkeypatch.setattr(cr.subprocess, "Popen", FakePopen)
    return calls


def test_run_colab_batch_happy_path_and_cleanup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    repo = _make_fake_repo(tmp_path)
    probe = {
        "found": True,
        "resolved_path": "/content/drive/MyDrive/Badminton Matches 2026",
        "gpu": "NVIDIA L4, 23034 MiB",
        "top_dirs": [],
        "videos": [
            {
                "name": "set1.mp4",
                "stem": "set1",
                "path": "/content/drive/MyDrive/Badminton Matches 2026/set1.mp4",
                "size_bytes": 1_200_000_000,
                "width": 1920,
                "height": 1080,
                "fps": 50.0,
                "duration_s": 400.0,
                "nb_frames": 20000,
                "skip": False,
                "skip_reason": "",
            }
        ],
    }
    calls = _mock_colab_env(monkeypatch, probe)

    res = cr.run_colab_batch(
        drive_folder="https://drive.google.com/drive/folders/1EXAMPLE_DRIVE_FOLDER_ID_00000001",
        session="test-sess",
        calibrations_dir=None,
        repo_root=repo,
        prompt_fn=lambda msg, default=None: default or "L4",
        confirm_fn=lambda msg, default=True: True,
    )

    assert res["ran"] is True
    assert res["resolved_path"] == "/content/drive/MyDrive/Badminton Matches 2026"
    subcmds = [c[3] for c in calls]
    assert subcmds.index("new") < subcmds.index("drivemount") < subcmds.index("exec")
    assert "upload" in subcmds
    assert subcmds[-2] == "stop" or "stop" in subcmds


def test_run_colab_batch_stops_vm_when_user_declines(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    repo = _make_fake_repo(tmp_path)
    probe = {
        "found": True,
        "resolved_path": "/content/drive/MyDrive/Badminton Matches 2026",
        "gpu": "NVIDIA L4, 23034 MiB",
        "top_dirs": [],
        "videos": [
            {
                "name": "set1.mp4",
                "stem": "set1",
                "path": "/content/drive/MyDrive/Badminton Matches 2026/set1.mp4",
                "size_bytes": 1_200_000_000,
                "width": 1920,
                "height": 1080,
                "fps": 50.0,
                "duration_s": 400.0,
                "nb_frames": 20000,
                "skip": False,
                "skip_reason": "",
            }
        ],
    }
    calls = _mock_colab_env(monkeypatch, probe)

    res = cr.run_colab_batch(
        drive_folder="1EXAMPLE_DRIVE_FOLDER_ID_00000001",
        gpu="L4",
        session="decline-sess",
        calibrations_dir=None,
        repo_root=repo,
        confirm_fn=lambda msg, default=True: False,
    )

    assert res["ran"] is False
    subcmds = [c[3] for c in calls]
    assert "upload" not in subcmds
    assert "stop" in subcmds


def test_run_colab_batch_stops_vm_on_remote_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    repo = _make_fake_repo(tmp_path)
    probe = {
        "found": True,
        "resolved_path": "/content/drive/MyDrive/Badminton Matches 2026",
        "gpu": "NVIDIA L4, 23034 MiB",
        "top_dirs": [],
        "videos": [
            {
                "name": "set1.mp4",
                "stem": "set1",
                "path": "/content/drive/MyDrive/Badminton Matches 2026/set1.mp4",
                "size_bytes": 1_200_000_000,
                "width": 1920,
                "height": 1080,
                "fps": 50.0,
                "duration_s": 400.0,
                "nb_frames": 20000,
                "skip": False,
                "skip_reason": "",
            }
        ],
    }
    calls = _mock_colab_env(monkeypatch, probe, fail_on_analyze=True)

    with pytest.raises(RuntimeError, match="Remote batch analysis failed"):
        cr.run_colab_batch(
            drive_folder="1EXAMPLE_DRIVE_FOLDER_ID_00000001",
            gpu="T4",
            session="fail-sess",
            calibrations_dir=None,
            repo_root=repo,
            assume_yes=True,
        )

    subcmds = [c[3] for c in calls]
    assert "stop" in subcmds


def test_run_colab_batch_aborts_before_analyze_when_setup_raises_with_rc0(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = _make_fake_repo(tmp_path)
    probe = {
        "found": True,
        "resolved_path": "/content/drive/MyDrive/Badminton Matches 2026",
        "gpu": "NVIDIA L4, 23034 MiB",
        "top_dirs": [],
        "videos": [
            {
                "name": "set1.mp4",
                "stem": "set1",
                "path": "/content/drive/MyDrive/Badminton Matches 2026/set1.mp4",
                "size_bytes": 1_200_000_000,
                "width": 1920,
                "height": 1080,
                "fps": 50.0,
                "duration_s": 400.0,
                "nb_frames": 20000,
                "skip": False,
                "skip_reason": "",
            }
        ],
    }
    calls = _mock_colab_env(monkeypatch, probe, fail_setup_with_rc0=True)

    with pytest.raises(RuntimeError, match="Remote setup failed"):
        cr.run_colab_batch(
            drive_folder="1EXAMPLE_DRIVE_FOLDER_ID_00000001",
            gpu="L4",
            session="setup-fail-sess",
            calibrations_dir=None,
            repo_root=repo,
            assume_yes=True,
        )

    exec_calls = [c for c in calls if len(c) > 3 and c[3] == "exec"]
    # Drive-mount check + probe + setup should run (batch analyze must NOT run after setup traceback)
    assert len(exec_calls) == 3
    subcmds = [c[3] for c in calls]
    assert "stop" in subcmds


def test_run_colab_batch_stops_vm_when_drivemount_fails_with_rc0(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import typer

    repo = _make_fake_repo(tmp_path)
    calls = _mock_colab_env(monkeypatch, {"found": False}, drive_mounted=False)

    with pytest.raises(typer.Exit):
        cr.run_colab_batch(
            drive_folder="1EXAMPLE_DRIVE_FOLDER_ID_00000001",
            gpu="L4",
            session="dm-fail-sess",
            calibrations_dir=None,
            repo_root=repo,
            confirm_fn=lambda msg, default=True: False,
        )

    exec_calls = [c for c in calls if len(c) > 3 and c[3] == "exec"]
    # Only the mount check ran; probe/upload/analyze must NOT run when Drive is unmounted
    assert len(exec_calls) == 1
    subcmds = [c[3] for c in calls]
    assert "stop" in subcmds


def test_colab_default_sample_fps_25_and_batch_script() -> None:
    l4 = cr.get_vm_spec("L4")
    v50 = cr.VideoProbeInfo(
        name="v50.mp4",
        stem="v50",
        path="/content/drive/MyDrive/match/v50.mp4",
        size_bytes=1_000_000_000,
        width=1920,
        height=1080,
        fps=50.0,
        duration_s=600.0,
        nb_frames=30000,
        skip=False,
    )
    v24 = cr.VideoProbeInfo(
        name="v24.mp4",
        stem="v24",
        path="/content/drive/MyDrive/match/v24.mp4",
        size_bytes=1_000_000_000,
        width=1920,
        height=1080,
        fps=24.0,
        duration_s=600.0,
        nb_frames=14400,
        skip=False,
    )

    rt_50_default = cr.estimate_video_runtime_s(v50, l4, render_video=False)
    rt_50_native = cr.estimate_video_runtime_s(v50, l4, render_video=False, sample_fps=None)
    assert rt_50_default < rt_50_native

    rt_24_default = cr.estimate_video_runtime_s(v24, l4, render_video=False)
    rt_24_native = cr.estimate_video_runtime_s(v24, l4, render_video=False, sample_fps=None)
    assert rt_24_default == pytest.approx(rt_24_native)

    script_25 = cr._build_batch_analyze_script(
        folder_path="/content/drive/MyDrive/match",
        video_names=["v50.mp4"],
        device="cuda",
        batch_size=32,
        render_video=False,
        enable_pose=True,
        sample_fps=25.0,
        court_alpha=0.18,
        export_playtime=False,
        has_local_cals_zip=False,
    )
    assert '"--sample-fps", str(CFG["sample_fps"])' in script_25
    assert '"sample_fps": 25.0' in script_25

    script_native = cr._build_batch_analyze_script(
        folder_path="/content/drive/MyDrive/match",
        video_names=["v50.mp4"],
        device="cuda",
        batch_size=32,
        render_video=False,
        enable_pose=True,
        sample_fps=None,
        court_alpha=0.18,
        export_playtime=False,
        has_local_cals_zip=False,
    )
    assert '"--sample-fps", "0"' in script_native
    assert '"sample_fps": null' in script_native


