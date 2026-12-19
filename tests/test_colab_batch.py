"""Tests for the Colab batch orchestrator, Drive parsing, cost estimation, and CLI lifecycle."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import typer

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


def test_colab_highlights_probe_cost_and_batch_script(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    l4 = cr.get_vm_spec("L4")
    v1 = cr.VideoProbeInfo(
        name="set1.mp4",
        stem="set1",
        path="/content/drive/MyDrive/match/set1.mp4",
        size_bytes=1_000_000_000,
        width=1920,
        height=1080,
        fps=50.0,
        duration_s=600.0,
        nb_frames=30000,
        skip=True,
        skip_reason="already in analytics/ & highlights/",
        game_number=1,
    )
    v2 = cr.VideoProbeInfo(
        name="set2.mp4",
        stem="set2",
        path="/content/drive/MyDrive/match/set2.mp4",
        size_bytes=1_000_000_000,
        width=1920,
        height=1080,
        fps=50.0,
        duration_s=600.0,
        nb_frames=30000,
        skip=False,
        game_number=2,
        highlight_only=True,
    )
    v3 = cr.VideoProbeInfo(
        name="set3.mp4",
        stem="set3",
        path="/content/drive/MyDrive/match/set3.mp4",
        size_bytes=1_000_000_000,
        width=1920,
        height=1080,
        fps=50.0,
        duration_s=600.0,
        nb_frames=30000,
        skip=False,
        game_number=3,
        highlight_only=False,
    )

    est = cr.estimate_batch_cost([v1, v2, v3], l4, render_video=True, generate_highlights=True)
    assert est.items[0].est_runtime_s == 0.0
    assert 0.0 < est.items[1].est_runtime_s < est.items[2].est_runtime_s
    table = cr.format_cost_table(est, balance_cu=1000.0)
    assert "SKIP" in table
    assert "HL-ONLY" in table
    assert "RUN" in table

    probe_multi = cr._build_probe_script(None, "match", render_video=True, overwrite=False, highlights=None)
    assert '"highlights": null' in probe_multi
    assert 'p.stem.endswith("_highlight")' in probe_multi
    assert "highlights_dir = folder / \"highlights\"" in probe_multi

    # Check run_colab_batch captures batch script args for multi-video vs single-video vs highlights=False
    captured_scripts: list[str] = []
    orig_popen = cr.subprocess.Popen

    repo = _make_fake_repo(tmp_path)
    multi_probe = {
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
                "skip": True,
                "skip_reason": "already in analytics/ & highlights/",
                "game_number": 1,
                "highlight_only": False,
            },
            {
                "name": "set2.mp4",
                "stem": "set2",
                "path": "/content/drive/MyDrive/Badminton Matches 2026/set2.mp4",
                "size_bytes": 1_200_000_000,
                "width": 1920,
                "height": 1080,
                "fps": 50.0,
                "duration_s": 400.0,
                "nb_frames": 20000,
                "skip": False,
                "skip_reason": "",
                "game_number": 2,
                "highlight_only": True,
            },
            {
                "name": "set3.mp4",
                "stem": "set3",
                "path": "/content/drive/MyDrive/Badminton Matches 2026/set3.mp4",
                "size_bytes": 1_200_000_000,
                "width": 1920,
                "height": 1080,
                "fps": 50.0,
                "duration_s": 400.0,
                "nb_frames": 20000,
                "skip": False,
                "skip_reason": "",
                "game_number": 3,
                "highlight_only": False,
            },
        ],
    }
    _mock_colab_env(monkeypatch, multi_probe)
    mock_popen_cls = cr.subprocess.Popen

    class RecordingPopen(mock_popen_cls):  # type: ignore[valid-type,misc]
        def __init__(self, cmd, **kwargs):
            script_path = Path(cmd[cmd.index("-f") + 1])
            captured_scripts.append(script_path.read_text(encoding="utf-8"))
            super().__init__(cmd, **kwargs)

    monkeypatch.setattr(cr.subprocess, "Popen", RecordingPopen)

    cr.run_colab_batch(
        drive_folder="1EXAMPLE_DRIVE_FOLDER_ID_00000001",
        gpu="L4",
        session="hl-multi",
        calibrations_dir=None,
        repo_root=repo,
        assume_yes=True,
        highlight_score=True,
        highlight_minimap=True,
        highlight_overlays=True,
        highlight_pad_s=0.4,
    )
    batch_script = next(s for s in captured_scripts if "GOODMINTON_BATCH_SUMMARY:" in s)
    assert '"generate_highlights": true' in batch_script
    assert '"highlight_score": true' in batch_script
    assert '"highlight_minimap": true' in batch_script
    assert '"highlight_overlays": true' in batch_script
    assert '"highlight_pad_s": 0.4' in batch_script
    assert '"video_game_numbers": {"set1.mp4": 1, "set2.mp4": 2, "set3.mp4": 3}' in batch_script
    assert '"highlight_only_videos": ["set2.mp4"]' in batch_script
    assert '"highlight", str(local_v)' in batch_script

    # highlights=False disables highlights even for multi-video
    captured_scripts.clear()
    cr.run_colab_batch(
        drive_folder="1EXAMPLE_DRIVE_FOLDER_ID_00000001",
        gpu="L4",
        session="hl-off",
        calibrations_dir=None,
        repo_root=repo,
        assume_yes=True,
        highlights=False,
    )
    batch_script_off = next(s for s in captured_scripts if "GOODMINTON_BATCH_SUMMARY:" in s)
    assert '"generate_highlights": false' in batch_script_off

    # Single-video Drive folder keeps generate_highlights=false by default
    captured_scripts.clear()
    single_probe = dict(multi_probe, videos=[dict(multi_probe["videos"][2], skip=False, game_number=1)])
    _mock_colab_env(monkeypatch, single_probe)
    mock_popen_single = cr.subprocess.Popen

    class RecordingPopenSingle(mock_popen_single):  # type: ignore[valid-type,misc]
        def __init__(self, cmd, **kwargs):
            script_path = Path(cmd[cmd.index("-f") + 1])
            captured_scripts.append(script_path.read_text(encoding="utf-8"))
            super().__init__(cmd, **kwargs)

    monkeypatch.setattr(cr.subprocess, "Popen", RecordingPopenSingle)
    cr.run_colab_batch(
        drive_folder="1EXAMPLE_DRIVE_FOLDER_ID_00000001",
        gpu="L4",
        session="hl-single",
        calibrations_dir=None,
        repo_root=repo,
        assume_yes=True,
    )
    batch_script_single = next(s for s in captured_scripts if "GOODMINTON_BATCH_SUMMARY:" in s)
    assert '"generate_highlights": false' in batch_script_single
    _ = orig_popen


def test_colab_highlights_only_mode_probe_setup_and_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 1. Probe script with highlights_only=True only requires match_analysis.json
    probe_hl_only = cr._build_probe_script(
        None, "match", render_video=True, overwrite=False, highlights_only=True
    )
    assert '"highlights_only": true' in probe_hl_only
    assert 'skip_reason = "no analytics JSON"' in probe_hl_only

    # 2. Lightweight setup script skips heavy ML packages
    setup_light = cr._build_setup_script(use_gpu=True, lightweight=True)
    assert "ultralytics" not in setup_light
    assert "onnxruntime" not in setup_light
    assert "GOODMINTON_SETUP_OK" in setup_light

    setup_full = cr._build_setup_script(use_gpu=True, lightweight=False)
    assert "ultralytics" in setup_full
    assert "onnxruntime-gpu" in setup_full

    # 3. Batch script stages JSON locally and passes --allow-empty without pre-skipping empty playtime_segments
    batch_script = cr._build_batch_analyze_script(
        folder_path="/content/drive/MyDrive/match",
        video_names=["set1.mp4"],
        device="cuda",
        batch_size=32,
        render_video=True,
        enable_pose=True,
        sample_fps=25.0,
        court_alpha=0.18,
        export_playtime=False,
        has_local_cals_zip=False,
        generate_highlights=True,
        video_game_numbers={"set1.mp4": 1},
        highlight_only_videos=["set1.mp4"],
    )
    assert '"--allow-empty"' in batch_script
    assert '"--match-type", str(CFG.get("match_type", "auto"))' in batch_script
    assert '"match_type": "auto"' in batch_script

    batch_singles = cr._build_batch_analyze_script(
        folder_path="/content/drive/MyDrive/match",
        video_names=["set1.mp4"],
        device="cuda",
        batch_size=32,
        render_video=True,
        enable_pose=True,
        sample_fps=25.0,
        court_alpha=0.18,
        export_playtime=False,
        has_local_cals_zip=False,
        match_type="singles",
    )
    assert '"match_type": "singles"' in batch_singles
    assert 'shutil.copy2(json_path, local_json)' in batch_script
    assert 'if not payload.get("playtime_segments"):' not in batch_script

    # 4. End-to-end run_colab_batch with highlights_only=True uses lightweight setup and skips cal upload
    repo = _make_fake_repo(tmp_path)
    cals_dir = tmp_path / "cals"
    cals_dir.mkdir()
    (cals_dir / "set1.json").write_text("{}", encoding="utf-8")

    hl_probe = {
        "found": True,
        "resolved_path": "/content/drive/MyDrive/Cau long 05122026",
        "gpu": "NVIDIA L4, 23034 MiB",
        "top_dirs": [],
        "videos": [
            {
                "name": "set1.mp4",
                "stem": "set1",
                "path": "/content/drive/MyDrive/Cau long 05122026/set1.mp4",
                "size_bytes": 2_000_000_000,
                "width": 1920,
                "height": 1080,
                "fps": 50.0,
                "duration_s": 559.0,
                "nb_frames": 27959,
                "skip": False,
                "skip_reason": "",
                "game_number": 1,
                "highlight_only": True,
            }
        ],
    }
    _mock_colab_env(monkeypatch, hl_probe)
    captured: list[str] = []
    mock_popen_cls = cr.subprocess.Popen

    class RecordingPopen(mock_popen_cls):  # type: ignore[valid-type,misc]
        def __init__(self, cmd, **kwargs):
            script_path = Path(cmd[cmd.index("-f") + 1])
            captured.append(script_path.read_text(encoding="utf-8"))
            super().__init__(cmd, **kwargs)

    monkeypatch.setattr(cr.subprocess, "Popen", RecordingPopen)

    res = cr.run_colab_batch(
        drive_folder="https://drive.google.com/drive/folders/1h8EkClxj1RgjBAw-dcXAGVtClSQEDLgB",
        gpu="L4",
        session="hl-only-test",
        calibrations_dir=cals_dir,
        repo_root=repo,
        assume_yes=True,
        highlights_only=True,
    )
    assert res["ran"] is True
    setup_sent = next(s for s in captured if "GOODMINTON_SETUP_OK" in s)
    assert "ultralytics" not in setup_sent
    batch_sent = next(s for s in captured if "GOODMINTON_BATCH_SUMMARY:" in s)
    assert '"highlight_only_videos": ["set1.mp4"]' in batch_sent
    assert '"generate_highlights": true' in batch_sent


def test_run_remote_script_retries_transient_connection_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = 0
    terminated = False
    monkeypatch.setattr(cr.time, "sleep", lambda _: None)

    class HangingStdout:
        def __init__(self, lines: list[str], fail_if_unterminated: bool = False):
            self._iter = iter(lines)
            self._fail_if_unterminated = fail_if_unterminated

        def __iter__(self):
            return self

        def __next__(self) -> str:
            try:
                return next(self._iter)
            except StopIteration:
                if self._fail_if_unterminated and not terminated:
                    raise AssertionError("stdout iteration should have broken before draining on disconnect")
                raise

        def close(self) -> None:
            pass

    class FlakyPopen:
        def __init__(self, cmd, **kwargs):
            nonlocal attempts
            attempts += 1
            self.returncode = 0
            if attempts == 1:
                self.stdout = HangingStdout(["RuntimeError: Connection was lost.\n"], fail_if_unterminated=True)
                self._rc = 0  # Even if child hadn't exited cleanly, disconnect triggers retry
            else:
                self.stdout = HangingStdout(["GOODMINTON_SETUP_OK\n"])
                self._rc = 0

        def terminate(self) -> None:
            nonlocal terminated
            terminated = True

        def wait(self, timeout=None) -> int:
            self.returncode = self._rc
            return self._rc

    monkeypatch.setattr(cr.subprocess, "Popen", FlakyPopen)
    rc, out = cr._run_remote_script("/usr/local/bin/colab", "oauth2", "sess", "print(1)", stream=False)
    assert attempts == 2
    assert terminated is True
    assert rc == 0
    assert "GOODMINTON_SETUP_OK" in out


def test_run_colab_batch_reuse_session_skips_new_and_drivemount(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = _make_fake_repo(tmp_path)
    probe = {
        "found": True,
        "resolved_path": "/content/drive/MyDrive/Cau long 05122026",
        "gpu": "NVIDIA L4, 23034 MiB",
        "top_dirs": [],
        "videos": [
            {
                "name": "set1.mp4",
                "stem": "set1",
                "path": "/content/drive/MyDrive/Cau long 05122026/set1.mp4",
                "size_bytes": 1_200_000_000,
                "width": 1920,
                "height": 1080,
                "fps": 50.0,
                "duration_s": 400.0,
                "nb_frames": 20000,
                "skip": False,
                "skip_reason": "",
                "game_number": 1,
                "highlight_only": True,
            }
        ],
    }
    calls = _mock_colab_env(monkeypatch, probe, drive_mounted=True)
    res = cr.run_colab_batch(
        drive_folder="1h8EkClxj1RgjBAw-dcXAGVtClSQEDLgB",
        gpu="L4",
        session="existing-sess",
        reuse_session=True,
        highlights_only=True,
        calibrations_dir=None,
        repo_root=repo,
        assume_yes=True,
    )
    assert res["ran"] is True
    subcmds = [c[3] for c in calls]
    assert "new" not in subcmds
    assert "drivemount" not in subcmds
    assert "stop" in subcmds


def test_run_remote_script_retries_transient_read_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = 0
    monkeypatch.setattr(cr.time, "sleep", lambda _: None)

    class FlakyTimeoutPopen:
        def __init__(self, cmd, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                self.stdout = iter(
                    ["ReadTimeout: HTTPSConnectionPool(host='colab.dev', port=443): Read timed out. (read timeout=10)\n"]
                )
                self._rc = 1
            else:
                self.stdout = iter(["GOODMINTON_SETUP_OK\n"])
                self._rc = 0
            self.returncode = self._rc

        def wait(self, timeout=None) -> int:
            return self._rc

    monkeypatch.setattr(cr.subprocess, "Popen", FlakyTimeoutPopen)
    rc, out = cr._run_remote_script("/usr/local/bin/colab", "oauth2", "sess", "print(1)", stream=False)
    assert attempts == 2
    assert rc == 0
    assert "GOODMINTON_SETUP_OK" in out


def test_upload_to_vm_retries_transient_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    attempts = 0
    monkeypatch.setattr(cr.time, "sleep", lambda _: None)

    def fake_run(cmd, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return cr.subprocess.CompletedProcess(cmd, 1, stdout="", stderr="ReadTimeout: timed out")
        return cr.subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(cr.subprocess, "run", fake_run)
    src = tmp_path / "goodminton_src.zip"
    src.write_bytes(b"zipdata")
    proc = cr._upload_to_vm("/usr/local/bin/colab", "oauth2", "sess", src, "/content/goodminton_src.zip")
    assert attempts == 2
    assert proc.returncode == 0


def test_build_batch_analyze_script_includes_overwrite_and_resume_check() -> None:
    script = cr._build_batch_analyze_script(
        folder_path="/content/drive/MyDrive/Matches",
        video_names=["set1.mp4"],
        device="cuda",
        batch_size=32,
        render_video=True,
        enable_pose=True,
        sample_fps=25.0,
        court_alpha=0.18,
        export_playtime=False,
        has_local_cals_zip=False,
        generate_highlights=True,
        overwrite=False,
    )
    assert '"overwrite": false' in script
    assert "outputs already present on Drive" in script


def test_estimate_batch_cost_matches_measured_l4_benchmarks() -> None:
    l4 = cr.get_vm_spec("L4")

    # Cau long 19122026: 9 full 1080p@29.97 videos with render + highlights -> actual 14726s, 11.10 CUs
    full_specs = [
        (520, 15598),
        (479, 14360),
        (520, 15586),
        (562, 16832),
        (439, 13165),
        (500, 14992),
        (549, 16442),
        (427, 12804),
        (405, 12141),
    ]
    full_videos = [
        cr.VideoProbeInfo(
            name=f"v{i}.mp4",
            stem=f"v{i}",
            path=f"/content/drive/MyDrive/Matches/v{i}.mp4",
            size_bytes=1_500_000_000,
            width=1920,
            height=1080,
            fps=29.97,
            duration_s=float(dur),
            nb_frames=nbf,
        )
        for i, (dur, nbf) in enumerate(full_specs, start=1)
    ]
    full_est = cr.estimate_batch_cost(
        full_videos,
        l4,
        live_cu_per_hr=2.73,
        render_video=True,
        sample_fps=25.0,
        enable_pose=True,
        generate_highlights=True,
    )
    assert full_est.total_runtime_s == pytest.approx(14726.0, rel=0.05)
    assert full_est.total_cu == pytest.approx(11.10, rel=0.05)

    # Cau long 05122026: 4 highlight-only 1080p@50 videos -> actual ~1642s
    hl_specs = [
        (559, 27959),
        (781, 39050),
        (431, 21550),
        (612, 30600),
    ]
    hl_videos = [
        cr.VideoProbeInfo(
            name=f"h{i}.mp4",
            stem=f"h{i}",
            path=f"/content/drive/MyDrive/Matches/h{i}.mp4",
            size_bytes=2_000_000_000,
            width=1920,
            height=1080,
            fps=50.0,
            duration_s=float(dur),
            nb_frames=nbf,
            highlight_only=True,
        )
        for i, (dur, nbf) in enumerate(hl_specs, start=1)
    ]
    hl_est = cr.estimate_batch_cost(
        hl_videos,
        l4,
        live_cu_per_hr=2.73,
        setup_overhead_s=45.0,
        generate_highlights=True,
    )
    assert hl_est.total_runtime_s == pytest.approx(1642.0, rel=0.20)


def test_colab_render_only_mode_probe_cost_setup_and_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import ast

    # 1. Probe script with render_only=True requires match_analysis.json and marks render_only=True
    probe_rnd = cr._build_probe_script(
        None, "match", render_video=True, overwrite=True, render_only=True
    )
    ast.parse(probe_rnd)
    assert '"render_only": true' in probe_rnd
    assert "only_rnd_mode = bool(CFG.get(\"render_only\"))" in probe_rnd

    # 2. Cost table shows RND-ONLY and scales by render_fps + 35s
    l4 = cr.get_vm_spec("L4")
    v = cr.VideoProbeInfo(
        name="set1.mp4",
        stem="set1",
        path="/content/drive/MyDrive/match/set1.mp4",
        size_bytes=1_500_000_000,
        width=1920,
        height=1080,
        fps=29.97,
        duration_s=520.0,
        nb_frames=15598,
        skip=False,
        game_number=1,
        render_only=True,
    )
    est = cr.estimate_batch_cost([v], l4, live_cu_per_hr=2.73, setup_overhead_s=45.0)
    assert est.items[0].est_runtime_s == pytest.approx((15598 / l4.render_fps) + 35.0)
    assert "RND-ONLY" in cr.format_cost_table(est, balance_cu=1423.27)

    # 3. Batch script uses `goodminton render` with --no-heatmap --no-update-json
    batch_script = cr._build_batch_analyze_script(
        folder_path="/content/drive/MyDrive/match",
        video_names=["set1.mp4"],
        device="cuda",
        batch_size=32,
        render_video=True,
        enable_pose=True,
        sample_fps=25.0,
        court_alpha=0.18,
        export_playtime=False,
        has_local_cals_zip=False,
        render_only_videos=["set1.mp4"],
        overwrite=True,
    )
    ast.parse(batch_script)
    assert '"render_only_videos": ["set1.mp4"]' in batch_script
    assert '"render", str(local_v), str(local_json)' in batch_script
    assert '"--no-heatmap"' in batch_script
    assert '"--no-update-json"' in batch_script

    # 4. End-to-end run_colab_batch with render_only=True uses lightweight setup and skips highlights
    repo = _make_fake_repo(tmp_path)
    rnd_probe = {
        "found": True,
        "resolved_path": "/content/drive/MyDrive/Cau long 19122026",
        "gpu": "NVIDIA L4, 23034 MiB",
        "top_dirs": [],
        "videos": [
            {
                "name": "set1.mp4",
                "stem": "set1",
                "path": "/content/drive/MyDrive/Cau long 19122026/set1.mp4",
                "size_bytes": 1_500_000_000,
                "width": 1920,
                "height": 1080,
                "fps": 29.97,
                "duration_s": 520.0,
                "nb_frames": 15598,
                "skip": False,
                "skip_reason": "",
                "game_number": 1,
                "highlight_only": False,
                "render_only": True,
            }
        ],
    }
    _mock_colab_env(monkeypatch, rnd_probe)
    captured: list[str] = []
    mock_popen_cls = cr.subprocess.Popen

    class RecordingPopen(mock_popen_cls):  # type: ignore[valid-type,misc]
        def __init__(self, cmd, **kwargs):
            script_path = Path(cmd[cmd.index("-f") + 1])
            captured.append(script_path.read_text(encoding="utf-8"))
            super().__init__(cmd, **kwargs)

    monkeypatch.setattr(cr.subprocess, "Popen", RecordingPopen)

    # Mutual exclusion check
    with pytest.raises(typer.BadParameter, match="cannot be used together"):
        cr.run_colab_batch(
            drive_folder="1uQhi04ji1pSc3mvv63q5e2IBw8pudBNq",
            gpu="L4",
            highlights_only=True,
            render_only=True,
            repo_root=repo,
            assume_yes=True,
        )

    res = cr.run_colab_batch(
        drive_folder="1uQhi04ji1pSc3mvv63q5e2IBw8pudBNq",
        gpu="L4",
        session="rnd-only-test",
        calibrations_dir=None,
        repo_root=repo,
        assume_yes=True,
        render_only=True,
        overwrite=True,
    )
    assert res["ran"] is True
    setup_sent = next(s for s in captured if "GOODMINTON_SETUP_OK" in s)
    assert "ultralytics" not in setup_sent
    batch_sent = next(s for s in captured if "GOODMINTON_BATCH_SUMMARY:" in s)
    assert '"render_only_videos": ["set1.mp4"]' in batch_sent
    assert '"generate_highlights": false' in batch_sent





