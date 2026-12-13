"""Unit tests for LangGraph V3 dual-channel episodic memory evolution."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from manim_harness.agent.graph import run_pipeline
from manim_harness.memory.episodic_memory import DualChannelMemoryBank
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
        ax = Axes()
        lbl = Text("Loss").to_edge(UP)
        self.play(Create(ax), Write(lbl))
```"""


def test_v3_cross_task_memory_distill_and_retrieve(tmp_path: Path) -> None:
    bank = DualChannelMemoryBank(tmp_path / "memory.db")
    vlm = MagicMock()
    vlm.review.return_value = VLMReviewResult(
        passed=True,
        score=9,
        prompt_tokens=150,
        completion_tokens=30,
    )

    # Task 1: fails layout probe once, fixes, succeeds -> should distill M+ and M-
    llm1 = FakeLLMClient([(CLEAN_CODE, 100, 40), (CLEAN_CODE, 120, 40)])
    runner1 = MagicMock()
    video1 = tmp_path / "t1" / "DemoScene.mp4"
    runner1.run.side_effect = [
        SandboxResult(
            success=True,
            exit_code=0,
            video_path=video1,
            duration_seconds=1.2,
            layout_probe=LayoutProbeResult(
                passed=False,
                frames_checked=2,
                violations=[
                    LayoutViolation(
                        type="TEXT_OVERLAP",
                        step=1,
                        object_a="Text('Loss')",
                        object_b="Text('Grad')",
                        overlap_ratio=0.5,
                        detail="Text('Loss') overlaps Text('Grad')",
                        suggestion="Move Text('Grad') UP by ~0.5 units.",
                    )
                ],
                formatted_feedback="[TEXT_OVERLAP] Text('Loss') overlaps Text('Grad')",
            ),
        ),
        SandboxResult(
            success=True,
            exit_code=0,
            video_path=video1,
            duration_seconds=1.4,
            layout_probe=LayoutProbeResult(passed=True, frames_checked=2, violations=[]),
        ),
    ]

    state1 = run_pipeline(
        prompt="Visualize gradient descent loss curve",
        output_dir=tmp_path / "t1",
        runner=runner1,
        llm_client=llm1,
        vlm_reviewer=vlm,
        memory_bank=bank,
        max_retries=3,
        enable_precheck=True,
        enable_layout_probe=True,
        enable_vlm_review=True,
        enable_memory=True,
    )

    assert state1["status"] == "succeeded"
    assert state1["memory_saved_pos"] == 1
    assert state1["memory_saved_neg"] == 1
    assert bank.stats()["positive_count"] == 1
    assert bank.stats()["negative_count"] == 1

    # Task 2: similar topic -> retrieves M+ and M- BEFORE generate_node!
    llm2 = FakeLLMClient([(CLEAN_CODE, 110, 40)])
    runner2 = MagicMock()
    video2 = tmp_path / "t2" / "DemoScene.mp4"
    runner2.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=video2,
        duration_seconds=1.1,
        layout_probe=LayoutProbeResult(passed=True, frames_checked=2, violations=[]),
    )

    state2 = run_pipeline(
        prompt="Animate gradient descent trajectory with loss label",
        output_dir=tmp_path / "t2",
        runner=runner2,
        llm_client=llm2,
        vlm_reviewer=vlm,
        memory_bank=bank,
        max_retries=3,
        enable_precheck=True,
        enable_layout_probe=True,
        enable_vlm_review=True,
        enable_memory=True,
    )

    assert state2["status"] == "succeeded"
    assert state2["memory_pos_hits"] == 1
    assert state2["memory_neg_hits"] == 1
    first_prompt = llm2.calls[0][1]["content"]
    assert "[M+ Positive Reference Patterns]" in first_prompt
    assert "[M- Known Pitfalls to Avoid]" in first_prompt
    assert "Text('Loss') overlaps Text('Grad')" in first_prompt

    trace2 = json.loads((tmp_path / "t2" / "trace.json").read_text(encoding="utf-8"))
    assert (tmp_path / "t2" / "trajectory.json").is_file()
    assert trace2["memory_pos_hits"] == 1
    assert trace2["memory_neg_hits"] == 1
    pos_entries = bank.list_entries("positive")
    assert pos_entries[0].used_success == 1
    assert pos_entries[0].used_fail == 0


def test_v0_leaves_layout_passed_none_and_skips_memory(tmp_path: Path) -> None:
    bank = DualChannelMemoryBank(tmp_path / "memory.db")
    llm = FakeLLMClient([(CLEAN_CODE, 80, 30)])
    runner = MagicMock()
    runner.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=tmp_path / "DemoScene.mp4",
        duration_seconds=1.0,
    )

    state = run_pipeline(
        prompt="Draw circle",
        output_dir=tmp_path,
        runner=runner,
        llm_client=llm,
        memory_bank=bank,
        max_retries=3,
        enable_precheck=False,
        enable_layout_probe=False,
        enable_vlm_review=False,
        enable_memory=False,
    )

    assert state["status"] == "succeeded"
    assert state["layout_passed"] is None
    assert bank.stats()["total_count"] == 0


def test_litellm_client_retries_transient_connection_error(monkeypatch) -> None:
    from types import SimpleNamespace

    import litellm
    import pytest

    from manim_harness.agent.graph import LiteLLMClient

    calls = 0

    def fake_completion(**kwargs):
        nonlocal calls
        calls += 1
        assert kwargs["timeout"] == 180.0
        if calls < 3:
            raise RuntimeError("peer closed connection without sending complete message body")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=22),
        )

    monkeypatch.setattr(litellm, "completion", fake_completion)
    client = LiteLLMClient(max_api_retries=3, retry_base_delay=0.0)
    content, p_toks, c_toks = client.complete(
        [{"role": "user", "content": "hi"}], "deepseek/deepseek-flash"
    )
    assert calls == 3
    assert content == "ok"
    assert (p_toks, c_toks) == (11, 22)

    auth_calls = 0

    def fake_auth_fail(**kwargs):
        nonlocal auth_calls
        auth_calls += 1
        raise litellm.AuthenticationError(
            message="bad key",
            llm_provider="deepseek",
            model="deepseek/deepseek-flash",
        )

    monkeypatch.setattr(litellm, "completion", fake_auth_fail)
    with pytest.raises(litellm.AuthenticationError):
        client.complete([{"role": "user", "content": "hi"}], "deepseek/deepseek-flash")
    assert auth_calls == 1

    assert litellm.suppress_debug_info is True

    balance_calls = 0

    def fake_balance_fail(**kwargs):
        nonlocal balance_calls
        balance_calls += 1
        raise RuntimeError("DeepseekException - Insufficient Balance")

    monkeypatch.setattr(litellm, "completion", fake_balance_fail)
    with pytest.raises(RuntimeError, match="Insufficient Balance"):
        client.complete([{"role": "user", "content": "hi"}], "deepseek/deepseek-flash")
    assert balance_calls == 1


def test_fix_node_includes_prior_attempt_history_and_failed_run_saves_m_minus(
    tmp_path: Path,
) -> None:
    bank = DualChannelMemoryBank(tmp_path / "memory.db")
    llm = FakeLLMClient([(CLEAN_CODE, 50, 20), (CLEAN_CODE, 60, 20), (CLEAN_CODE, 70, 20)])
    runner = MagicMock()
    runner.run.side_effect = [
        SandboxResult(
            success=False,
            exit_code=1,
            error_summary="ValueError: bad x_range",
            duration_seconds=1.0,
        ),
        SandboxResult(
            success=False,
            exit_code=1,
            error_summary="TypeError: missing arg",
            duration_seconds=1.0,
        ),
        SandboxResult(
            success=False,
            exit_code=1,
            error_summary="RuntimeError: still broken",
            duration_seconds=1.0,
        ),
    ]

    state = run_pipeline(
        prompt="Plot gradient descent convergence",
        output_dir=tmp_path / "fail_run",
        runner=runner,
        llm_client=llm,
        memory_bank=bank,
        max_retries=3,
        enable_precheck=True,
        enable_layout_probe=False,
        enable_vlm_review=False,
        enable_memory=True,
    )

    assert state["status"] == "failed_max_retries"
    assert state["memory_saved_pos"] == 0
    assert state["memory_saved_neg"] == 0
    assert bank.stats()["positive_count"] == 0
    assert bank.stats()["negative_count"] == 0

    # Third LLM call (attempt 3 fix) should include attempt 1 failure in prior history
    second_fix_prompt = llm.calls[2][1]["content"]
    assert "Previous failed attempts (do NOT regress earlier fixes):" in second_fix_prompt
    assert "ValueError: bad x_range" in second_fix_prompt


def test_v3_freeze_memory_reads_without_mutating_bank(tmp_path: Path) -> None:
    bank = DualChannelMemoryBank(tmp_path / "frozen.db")
    bank.add_positive(
        topic="gradient descent on x squared",
        pattern="Use ValueTracker with always_redraw tangent",
        code_snippet="tracker = ValueTracker(3.0)",
        score=9,
    )
    before_stats = bank.stats()

    llm = FakeLLMClient([(CLEAN_CODE, 80, 30)])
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
    vlm.review.return_value = VLMReviewResult(passed=True, score=9)

    state = run_pipeline(
        prompt="Animate gradient descent on x squared",
        output_dir=tmp_path / "heldout",
        runner=runner,
        llm_client=llm,
        vlm_reviewer=vlm,
        memory_bank=bank,
        enable_precheck=True,
        enable_layout_probe=True,
        enable_vlm_review=True,
        enable_memory=True,
        freeze_memory=True,
    )

    assert state["status"] == "succeeded"
    assert state["memory_pos_hits"] == 1
    assert state["memory_saved_pos"] == 0
    assert state["memory_saved_neg"] == 0
    assert bank.stats() == before_stats
