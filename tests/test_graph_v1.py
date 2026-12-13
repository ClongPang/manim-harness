"""Unit tests for the LangGraph V1 loop with 10ms AST static precheck."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from manim_harness.agent.graph import run_pipeline
from manim_harness.sandbox.docker_runner import SandboxResult


class FakeLLMClient:
    """Deterministic sequence-based LLM mock."""

    def __init__(self, responses: list[tuple[str, int, int]]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]], model: str) -> tuple[str, int, int]:
        self.calls.append(messages)
        return self._responses.pop(0)


BROKEN_DEPRECATED_CODE = """```python
from manim import *

class DemoScene(Scene):
    def construct(self):
        c = Circle()
        self.play(ShowCreation(c))
```"""

VALID_CE_CODE = """```python
from manim import *

class DemoScene(Scene):
    def construct(self):
        c = Circle()
        self.play(Create(c))
```"""


def test_v1_precheck_intercepts_before_docker_and_recovers(tmp_path: Path) -> None:
    llm = FakeLLMClient(
        [
            (BROKEN_DEPRECATED_CODE, 100, 40),
            (VALID_CE_CODE, 150, 50),
        ]
    )
    runner = MagicMock()
    video = tmp_path / "DemoScene.mp4"
    runner.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=video,
        duration_seconds=2.0,
    )

    state = run_pipeline(
        prompt="Draw a circle",
        output_dir=tmp_path,
        runner=runner,
        llm_client=llm,
        max_retries=3,
        enable_precheck=True,
        enable_layout_probe=False,
    )

    assert state["status"] == "succeeded"
    assert state["precheck_catches"] == 1
    assert state["attempt"] == 2
    assert runner.run.call_count == 1
    assert state["history"][0]["stage"] == "precheck"
    assert state["history"][0]["success"] is False
    assert state["history"][1]["stage"] == "render"
    assert state["history"][1]["success"] is True
    assert "ShowCreation" in llm.calls[1][1]["content"]

    trace = json.loads((tmp_path / "trace.json").read_text(encoding="utf-8"))
    assert (tmp_path / "trajectory.json").is_file()
    assert trace["precheck_catches"] == 1


def test_v0_mode_bypasses_precheck_and_hits_sandbox_directly(tmp_path: Path) -> None:
    llm = FakeLLMClient(
        [
            (BROKEN_DEPRECATED_CODE, 100, 40),
            (VALID_CE_CODE, 150, 50),
        ]
    )
    runner = MagicMock()
    video = tmp_path / "DemoScene.mp4"
    runner.run.side_effect = [
        SandboxResult(
            success=False,
            exit_code=1,
            error_summary="NameError: name 'ShowCreation' is not defined",
            duration_seconds=1.1,
        ),
        SandboxResult(
            success=True,
            exit_code=0,
            video_path=video,
            duration_seconds=2.0,
        ),
    ]

    state = run_pipeline(
        prompt="Draw a circle",
        output_dir=tmp_path,
        runner=runner,
        llm_client=llm,
        max_retries=3,
        enable_precheck=False,
        enable_layout_probe=False,
    )

    assert state["status"] == "succeeded"
    assert state["precheck_catches"] == 0
    assert runner.run.call_count == 2
    assert state["history"][0]["stage"] == "render"


def test_v1_repeated_precheck_failures_trigger_max_retries_fuse(tmp_path: Path) -> None:
    llm = FakeLLMClient(
        [
            (BROKEN_DEPRECATED_CODE, 80, 30),
            (BROKEN_DEPRECATED_CODE, 90, 30),
        ]
    )
    runner = MagicMock()

    state = run_pipeline(
        prompt="Draw a circle",
        output_dir=tmp_path,
        runner=runner,
        llm_client=llm,
        max_retries=2,
        enable_precheck=True,
    )

    assert state["status"] == "failed_max_retries"
    assert state["attempt"] == 2
    assert state["precheck_catches"] == 2
    assert runner.run.call_count == 0
