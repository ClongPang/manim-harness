"""Integration and security tests requiring a running Docker daemon and built sandbox image."""

from __future__ import annotations

from pathlib import Path

import pytest

from manim_harness.sandbox.docker_runner import DockerSandboxRunner, SandboxConfig


@pytest.fixture
def live_runner() -> DockerSandboxRunner:
    runner = DockerSandboxRunner(SandboxConfig(timeout_seconds=30))
    ok, detail = runner.is_docker_available()
    if not ok:
        pytest.skip(f"Docker daemon not available: {detail}")
    if not runner.image_exists():
        pytest.skip(f"Sandbox image '{runner.config.image}' not built yet")
    return runner


@pytest.mark.docker
def test_sandbox_renders_valid_scene(live_runner: DockerSandboxRunner, tmp_path: Path) -> None:
    code = """
from manim import *

class SquareToCircle(Scene):
    def construct(self):
        sq = Square()
        ci = Circle()
        self.play(Create(sq))
        self.play(Transform(sq, ci))
        self.wait(0.5)
"""
    result = live_runner.run(code, tmp_path)
    assert result.success is True, result.error_summary
    assert result.video_path is not None and result.video_path.exists()
    assert result.video_path.stat().st_size > 0


@pytest.mark.docker
def test_offline_tracker_with_read_only_beats(live_runner: DockerSandboxRunner, tmp_path: Path) -> None:
    code = """
from manim import *
import os

class NarratedScene(Scene):
    def construct(self):
        assert os.statvfs("/work/narration_beats.json").f_flag & os.ST_RDONLY
        with self.narration_beat(1) as tracker:
            dot = Dot()
            self.play(FadeIn(dot), run_time=tracker.time_until_bookmark("move"))
            assert abs(tracker.elapsed - 0.4) < 0.07
            self.play(dot.animate.shift(RIGHT), run_time=tracker.get_remaining_duration())
"""
    beat = {"audio_duration_sec": 1.0, "bookmarks": {"move": 0.3}}
    result = live_runner.run(code, tmp_path, narration_beats={"beats": {"1": beat}})
    assert result.success, result.error_summary
    entry = result.timeline_manifest["entries"][0]
    assert not entry["missing_bookmarks"]
    assert entry["overflow_sec"] == 0
    assert entry["video_end_sec"] == pytest.approx(1.45, abs=0.08)


@pytest.mark.docker
def test_sandbox_blocks_network_access(live_runner: DockerSandboxRunner, tmp_path: Path) -> None:
    code = """
import urllib.request
from manim import *

class NetworkAttempt(Scene):
    def construct(self):
        urllib.request.urlopen("https://example.com", timeout=3)
"""
    result = live_runner.run(code, tmp_path)
    assert result.success is False
    assert result.exit_code != 0


@pytest.mark.docker
def test_sandbox_kills_infinite_loop(tmp_path: Path) -> None:
    runner = DockerSandboxRunner(SandboxConfig(timeout_seconds=5))
    ok, detail = runner.is_docker_available()
    if not ok or not runner.image_exists():
        pytest.skip(f"Docker/image unavailable: {detail}")

    code = """
from manim import *

class InfiniteLoop(Scene):
    def construct(self):
        while True:
            pass
"""
    result = runner.run(code, tmp_path)
    assert result.success is False
    assert result.timed_out is True


@pytest.mark.docker
def test_sandbox_layout_probe_catches_overlap_and_oob(
    live_runner: DockerSandboxRunner, tmp_path: Path
) -> None:
    code = """
from manim import *

class BadLayoutScene(Scene):
    def construct(self):
        t1 = Text("Overlapping Title", font_size=40).move_to(ORIGIN)
        t2 = Text("Blocked Subtitle", font_size=40).move_to(UP * 0.1)
        t3 = Text("Way Off Screen Edge Label", font_size=40).move_to(RIGHT * 6.8)
        self.play(Write(t1), Write(t2), Write(t3))
        self.wait(0.2)
"""
    result = live_runner.run(code, tmp_path, enable_layout_probe=True)
    assert result.success is True, result.error_summary
    assert result.layout_probe is not None
    assert result.layout_probe.passed is False
    types = {v.type for v in result.layout_probe.violations}
    assert "TEXT_OVERLAP" in types
    assert "OUT_OF_BOUNDS" in types


@pytest.mark.docker
def test_sandbox_layout_probe_passes_clean_scene(
    live_runner: DockerSandboxRunner, tmp_path: Path
) -> None:
    code = """
from manim import *

class CleanLayoutScene(Scene):
    def construct(self):
        ax = Axes(x_range=[-3, 3, 1], y_range=[-2, 2, 1])
        title = Text("Clean Title", font_size=36).to_edge(UP, buff=0.4)
        eq = MathTex(r"y = x^2").to_edge(DOWN, buff=0.4)
        self.play(Create(ax), Write(title), Write(eq))
        self.wait(0.2)
"""
    result = live_runner.run(code, tmp_path, enable_layout_probe=True)
    assert result.success is True, result.error_summary
    assert result.layout_probe is not None
    assert result.layout_probe.passed is True, result.layout_probe.formatted_feedback
