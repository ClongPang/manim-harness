"""Unit tests for the LangGraph V0 self-healing loop."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from manim_harness.agent.graph import run_pipeline
from manim_harness.agent.prompts import extract_python_code
from manim_harness.sandbox.docker_runner import SandboxResult


class FakeLLMClient:
    """Deterministic sequence-based LLM mock."""

    def __init__(self, responses: list[tuple[str, int, int]]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]], model: str) -> tuple[str, int, int]:
        self.calls.append(messages)
        return self._responses.pop(0)


def test_v0_first_attempt_pass(tmp_path: Path) -> None:
    llm = FakeLLMClient(
        [
            ("```python\nfrom manim import *\nclass S(Scene):\n    pass\n```", 100, 50),
        ]
    )
    runner = MagicMock()
    video = tmp_path / "S.mp4"
    runner.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=video,
        duration_seconds=1.2,
    )

    state = run_pipeline(
        prompt="Draw a circle",
        output_dir=tmp_path,
        runner=runner,
        llm_client=llm,
        max_retries=3,
        enable_precheck=False,
        enable_layout_probe=False,
        enable_vlm_review=False,
        enable_memory=False,
    )

    assert state["status"] == "succeeded"
    assert state["attempt"] == 1
    assert state["video_path"] == str(video)
    assert state["total_prompt_tokens"] == 100
    assert state["total_completion_tokens"] == 50
    assert len(state["history"]) == 1
    assert (tmp_path / "scene.py").exists()
    trace = json.loads((tmp_path / "trace.json").read_text(encoding="utf-8"))
    assert trace["status"] == "succeeded"


def test_v0_fail_once_then_fix_and_pass(tmp_path: Path) -> None:
    llm = FakeLLMClient(
        [
            ("```python\nfrom manim import *\n# broken\n```", 120, 40),
            ("```python\nfrom manim import *\n# fixed\n```", 200, 60),
        ]
    )
    runner = MagicMock()
    video = tmp_path / "Fixed.mp4"
    runner.run.side_effect = [
        SandboxResult(
            success=False,
            exit_code=1,
            error_summary="NameError: name 'ShowCreation' is not defined",
            duration_seconds=0.8,
        ),
        SandboxResult(
            success=True,
            exit_code=0,
            video_path=video,
            duration_seconds=1.5,
        ),
    ]

    state = run_pipeline(
        prompt="Animate square",
        output_dir=tmp_path,
        runner=runner,
        llm_client=llm,
        max_retries=3,
        enable_precheck=False,
        enable_layout_probe=False,
        enable_vlm_review=False,
        enable_memory=False,
    )

    assert state["status"] == "succeeded"
    assert state["attempt"] == 2
    assert len(state["history"]) == 2
    assert state["history"][0]["success"] is False
    assert state["history"][1]["success"] is True
    assert state["total_prompt_tokens"] == 320
    assert state["total_completion_tokens"] == 100
    assert len(llm.calls) == 2
    assert "NameError: name 'ShowCreation' is not defined" in llm.calls[1][1]["content"]


def test_v0_max_retries_fuse(tmp_path: Path) -> None:
    llm = FakeLLMClient(
        [
            ("code1", 50, 20),
            ("code2", 60, 25),
        ]
    )
    runner = MagicMock()
    runner.run.return_value = SandboxResult(
        success=False,
        exit_code=1,
        error_summary="SyntaxError: invalid syntax",
        duration_seconds=0.5,
    )

    state = run_pipeline(
        prompt="Broken task",
        output_dir=tmp_path,
        runner=runner,
        llm_client=llm,
        max_retries=2,
        enable_precheck=False,
        enable_layout_probe=False,
        enable_vlm_review=False,
        enable_memory=False,
    )

    assert state["status"] == "failed_max_retries"
    assert state["attempt"] == 2
    assert len(state["history"]) == 2
    assert runner.run.call_count == 2
    assert len(llm.calls) == 2


def test_extract_python_code_fenced_and_raw() -> None:
    fenced = "Here is the code:\n```python\nfrom manim import *\nprint(1)\n```\nDone."
    assert extract_python_code(fenced) == "from manim import *\nprint(1)\n"

    raw = "from manim import *\nclass Demo(Scene):\n    pass"
    assert extract_python_code(raw) == "from manim import *\nclass Demo(Scene):\n    pass\n"
