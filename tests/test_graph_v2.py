"""Unit tests for the LangGraph V2 dual-layer layout probe + VLM funnel."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from manim_harness.agent.graph import run_pipeline
from manim_harness.sandbox.docker_runner import SandboxResult
from manim_harness.verify.layout_probe import LayoutProbeResult, LayoutViolation
from manim_harness.verify.vlm_reviewer import VLMReviewResult


class FakeLLMClient:
    def __init__(self, responses: list[tuple[str, int, int]]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]], model: str) -> tuple[str, int, int]:
        self.calls.append(messages)
        return self._responses.pop(0)


CLEAN_CODE = """```python
from manim import *

class DemoScene(Scene):
    def construct(self):
        t = Text("Clean")
        self.play(Write(t))
```"""


def test_v2_dual_layer_funnel_skips_vlm_on_layout_failure(tmp_path: Path) -> None:
    llm = FakeLLMClient(
        [
            (CLEAN_CODE, 100, 40),
            (CLEAN_CODE, 140, 50),
        ]
    )
    runner = MagicMock()
    video = tmp_path / "DemoScene.mp4"
    runner.run.side_effect = [
        SandboxResult(
            success=True,
            exit_code=0,
            video_path=video,
            duration_seconds=1.5,
            layout_probe=LayoutProbeResult(
                passed=False,
                frames_checked=2,
                violations=[
                    LayoutViolation(
                        type="TEXT_OVERLAP",
                        step=1,
                        object_a="Text('A')",
                        object_b="Text('B')",
                        overlap_ratio=0.45,
                        detail="Overlap",
                        suggestion="Move Text('B') UP by ~0.60 units.",
                    )
                ],
                formatted_feedback="Overlap detected: Move Text('B') UP by ~0.60 units.",
            ),
        ),
        SandboxResult(
            success=True,
            exit_code=0,
            video_path=video,
            duration_seconds=1.6,
            layout_probe=LayoutProbeResult(passed=True, frames_checked=2, violations=[]),
        ),
    ]

    vlm = MagicMock()
    vlm.review.return_value = VLMReviewResult(
        passed=True,
        score=9,
        prompt_tokens=200,
        completion_tokens=40,
    )

    state = run_pipeline(
        prompt="Show A and B",
        output_dir=tmp_path,
        runner=runner,
        llm_client=llm,
        vlm_reviewer=vlm,
        max_retries=3,
        enable_precheck=True,
        enable_layout_probe=True,
        enable_vlm_review=True,
    )

    assert state["status"] == "succeeded"
    assert state["layout_probe_catches"] == 1
    assert state["vlm_rejections"] == 0
    assert state["last_vlm_score"] == 9
    assert state["layout_passed"] is True
    assert state["vlm_passed"] is True
    # VLM called ONLY ONCE (on attempt 2 after layout probe passed)!
    assert vlm.review.call_count == 1
    assert state["total_prompt_tokens"] == 440
    assert "Overlap detected" in llm.calls[1][1]["content"]

    trace = json.loads((tmp_path / "trace.json").read_text(encoding="utf-8"))
    assert (tmp_path / "trajectory.json").is_file()
    assert trace["layout_probe_catches"] == 1
    assert trace["last_vlm_score"] == 9


def test_v2_vlm_rejection_triggers_fix_and_recovers(tmp_path: Path) -> None:
    llm = FakeLLMClient(
        [
            (CLEAN_CODE, 100, 40),
            (CLEAN_CODE, 140, 50),
        ]
    )
    runner = MagicMock()
    video = tmp_path / "DemoScene.mp4"
    runner.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=video,
        duration_seconds=1.2,
        layout_probe=LayoutProbeResult(passed=True, frames_checked=2, violations=[]),
    )

    vlm = MagicMock()
    vlm.review.side_effect = [
        VLMReviewResult(
            passed=False,
            score=4,
            issues=["Missing axis labels"],
            fix_suggestion="Add x and y axis labels",
            prompt_tokens=200,
            completion_tokens=50,
            formatted_feedback="VLM rejected (score=4/10): Missing axis labels",
        ),
        VLMReviewResult(
            passed=True,
            score=8,
            prompt_tokens=200,
            completion_tokens=40,
        ),
    ]

    state = run_pipeline(
        prompt="Plot sine wave",
        output_dir=tmp_path,
        runner=runner,
        llm_client=llm,
        vlm_reviewer=vlm,
        max_retries=3,
        enable_precheck=True,
        enable_layout_probe=True,
        enable_vlm_review=True,
    )

    assert state["status"] == "succeeded"
    assert state["attempt"] == 2
    assert state["vlm_rejections"] == 1
    assert state["last_vlm_score"] == 8
    assert vlm.review.call_count == 2
    assert "Missing axis labels" in llm.calls[1][1]["content"]


def test_v2_geometry_only_succeeds_without_vlm(tmp_path: Path) -> None:
    llm = FakeLLMClient([(CLEAN_CODE, 90, 30)])
    runner = MagicMock()
    video = tmp_path / "DemoScene.mp4"
    runner.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=video,
        duration_seconds=1.0,
        layout_probe=LayoutProbeResult(passed=True, frames_checked=1, violations=[]),
    )
    vlm = MagicMock()

    state = run_pipeline(
        prompt="Simple text",
        output_dir=tmp_path,
        runner=runner,
        llm_client=llm,
        vlm_reviewer=vlm,
        max_retries=3,
        enable_precheck=True,
        enable_layout_probe=True,
        enable_vlm_review=False,
    )

    assert state["status"] == "succeeded"
    assert state["layout_passed"] is True
    assert vlm.review.call_count == 0


def test_v2_best_of_attempts_restores_prior_video_when_fix_regresses(tmp_path: Path) -> None:
    good_code = """```python
from manim import *

class DemoScene(Scene):
    def construct(self):
        t = Text("Good v1")
        self.play(Write(t))
```"""
    broken_code = """```python
from manim import *

class DemoScene(Scene):
    def construct(self):
        t = Text("Broken v2")
        self.play(Write(t))
```"""
    llm = FakeLLMClient([(good_code, 100, 40), (broken_code, 120, 40)])

    rendered_video = tmp_path / "GeneratedScene.mp4"

    def fake_run(code: str, output_dir: Path, enable_layout_probe: bool = False) -> SandboxResult:
        if "Good v1" in code:
            rendered_video.write_bytes(b"good-mp4-bytes")
            return SandboxResult(
                success=True,
                exit_code=0,
                video_path=rendered_video,
                duration_seconds=1.2,
                layout_probe=LayoutProbeResult(passed=True, frames_checked=1, violations=[]),
            )
        rendered_video.unlink(missing_ok=True)
        return SandboxResult(
            success=False,
            exit_code=1,
            video_path=None,
            duration_seconds=0.8,
            error_summary="RuntimeError: broken fix",
        )

    runner = MagicMock()
    runner.run.side_effect = fake_run

    vlm = MagicMock()
    vlm.review.return_value = VLMReviewResult(
        passed=False,
        score=6,
        issues=["Minor spacing"],
        fix_suggestion="Increase buff",
        prompt_tokens=150,
        completion_tokens=30,
        formatted_feedback="VLM rejected (score=6/10): Minor spacing",
    )

    state = run_pipeline(
        prompt="Show title",
        output_dir=tmp_path,
        runner=runner,
        llm_client=llm,
        vlm_reviewer=vlm,
        max_retries=2,
        enable_precheck=True,
        enable_layout_probe=True,
        enable_vlm_review=True,
    )

    assert state["status"] == "failed_max_retries"
    assert state["last_vlm_score"] == 6
    assert state["video_path"] == str(rendered_video)
    assert rendered_video.read_bytes() == b"good-mp4-bytes"
    assert "Good v1" in (tmp_path / "scene.py").read_text(encoding="utf-8")
    assert not (tmp_path / ".best_scene.mp4").exists()
