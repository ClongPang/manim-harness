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
    assert trace["variant"] == "v2"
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
