"""Unit tests for the Docker sandbox runner (no live Docker daemon required)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

from manim_harness.sandbox.docker_runner import (
    DockerSandboxRunner,
    SandboxConfig,
    extract_error_summary,
    extract_scene_name,
)


def test_extract_scene_name_standard_and_3d() -> None:
    code = """
from manim import *

class Helper:
    pass

class BubbleSortDemo(Scene):
    def construct(self):
        pass
"""
    assert extract_scene_name(code) == "BubbleSortDemo"

    code_3d = """
import manim as m

class SurfacePlot(m.ThreeDScene):
    def construct(self):
        pass
"""
    assert extract_scene_name(code_3d) == "SurfacePlot"


def test_extract_scene_name_syntax_error_fallback() -> None:
    broken = "class Broken(Scene:\n    pass"
    assert extract_scene_name(broken) == "GeneratedScene"


def test_extract_error_summary_prefers_traceback() -> None:
    stderr = (
        "Manim Community v0.18.1\n"
        "Animation 0: Create(Circle):  50%|#####     | 15/30\r\n"
        "Traceback (most recent call last):\n"
        '  File "/work/scene.py", line 8, in construct\n'
        "    self.play(ShowCreation(c))\n"
        "NameError: name 'ShowCreation' is not defined\n"
    )
    summary = extract_error_summary(stderr)
    assert summary.startswith("Traceback (most recent call last):")
    assert "NameError: name 'ShowCreation' is not defined" in summary
    assert "Animation 0" not in summary


def test_build_docker_command_hardening_flags() -> None:
    runner = DockerSandboxRunner(
        SandboxConfig(
            image="manim-harness-sandbox:latest",
            memory_limit="2g",
            cpus="2.0",
            pids_limit=128,
            quality="ql",
            network_disabled=True,
        )
    )
    cmd = runner.build_docker_command(
        work_dir=Path("/tmp/work"),
        scene_name="DemoScene",
        container_name="manim_sb_test123",
    )
    assert cmd[:5] == ["docker", "run", "--rm", "--name", "manim_sb_test123"]
    assert "--network=none" in cmd
    assert "--read-only" in cmd
    assert "--tmpfs" in cmd
    assert "--cap-drop=ALL" in cmd
    assert "--security-opt=no-new-privileges:true" in cmd
    assert "--memory=2g" in cmd
    assert "--memory-swap=2g" in cmd
    assert "--cpus=2.0" in cmd
    assert "--pids-limit=128" in cmd
    assert cmd[-5:] == ["manim", "-ql", "--media_dir", "/work/media", "/work/scene.py", "DemoScene"][-5:]


def test_run_timeout_kills_container(tmp_path: Path) -> None:
    runner = DockerSandboxRunner(SandboxConfig(timeout_seconds=5))
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs):
        calls.append(cmd)
        if cmd[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=5)
        return MagicMock(returncode=0, stdout="", stderr="")

    with patch("manim_harness.sandbox.docker_runner.subprocess.run", side_effect=fake_run):
        result = runner.run("class LoopScene(Scene):\n    def construct(self): pass\n", tmp_path)

    assert result.success is False
    assert result.timed_out is True
    assert result.exit_code == -1
    assert "timed out after 5s" in result.error_summary
    assert any(c[:3] == ["docker", "rm", "-f"] for c in calls)


def test_run_success_copies_mp4(tmp_path: Path) -> None:
    runner = DockerSandboxRunner()
    output_dir = tmp_path / "out"

    def fake_run(cmd: list[str], **kwargs):
        # Locate mounted host temp work dir from `-v <work_dir>:/work:rw`
        v_idx = cmd.index("-v") + 1
        host_work_dir = Path(cmd[v_idx].split(":")[0])
        partial_dir = host_work_dir / "media" / "videos" / "scene" / "480p15" / "partial_movie_files"
        partial_dir.mkdir(parents=True, exist_ok=True)
        (partial_dir / "001.mp4").write_bytes(b"partial")

        final_mp4 = host_work_dir / "media" / "videos" / "scene" / "480p15" / "MyScene.mp4"
        final_mp4.parent.mkdir(parents=True, exist_ok=True)
        final_mp4.write_bytes(b"final-video-bytes")
        return MagicMock(returncode=0, stdout="ok", stderr="")

    with patch("manim_harness.sandbox.docker_runner.subprocess.run", side_effect=fake_run):
        result = runner.run("class MyScene(Scene):\n    def construct(self): pass\n", output_dir)

    assert result.success is True
    assert result.video_path == output_dir / "MyScene.mp4"
    assert result.video_path.read_bytes() == b"final-video-bytes"


def test_run_cancel_event_kills_container(tmp_path: Path) -> None:
    import threading

    runner = DockerSandboxRunner(SandboxConfig(timeout_seconds=30))
    cancel_ev = threading.Event()
    rm_calls: list[list[str]] = []

    fake_popen = MagicMock()
    fake_popen.poll.side_effect = lambda: (cancel_ev.set() or None)
    fake_popen.communicate.return_value = ("", "")

    def fake_run(cmd: list[str], **kwargs):
        rm_calls.append(cmd)
        return MagicMock(returncode=0, stdout="", stderr="")

    with (
        patch("manim_harness.sandbox.docker_runner.subprocess.Popen", return_value=fake_popen),
        patch("manim_harness.sandbox.docker_runner.subprocess.run", side_effect=fake_run),
    ):
        result = runner.run(
            "class CancelScene(Scene):\n    def construct(self): pass\n",
            tmp_path,
            cancel_event=cancel_ev,
        )

    assert result.success is False
    assert result.exit_code == -2
    assert "cancelled" in result.error_summary.lower()
    assert any(c[:3] == ["docker", "rm", "-f"] for c in rm_calls)
