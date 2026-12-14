"""Unit tests for LangGraph V3 dual-channel episodic memory evolution."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from manim_harness.agent.graph import StageRetryPolicy, run_pipeline
from manim_harness.memory.episodic_memory import DualChannelMemoryBank
from manim_harness.memory.judge import MemoryRelevanceJudge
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


def test_memory_judge_trace_usage_and_outcomes(tmp_path: Path) -> None:
    bank = DualChannelMemoryBank(tmp_path / "mem.db")
    keep = bank.add_positive("Gradient descent", "Bind a moving label", "tracker = ValueTracker()")
    drop = bank.add_positive("Gradient descent", "Display the static formula")
    raw = json.dumps(
        {
            "decisions": [
                {"id": keep, "verdict": "use_rule_only", "reason": "动态标签"},
                {"id": drop, "verdict": "drop", "reason": "静态公式"},
            ]
        }
    )
    judge_client = FakeLLMClient([(raw, 17, 9)])
    writer = FakeLLMClient([(CLEAN_CODE, 80, 30), ("{}", 7, 3)])
    runner = MagicMock()
    runner.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=tmp_path / "DemoScene.mp4",
        duration_seconds=1,
    )
    state = run_pipeline(
        prompt="Animate gradient descent",
        output_dir=tmp_path,
        runner=runner,
        llm_client=writer,
        memory_bank=bank,
        memory_judge=MemoryRelevanceJudge(judge_client, "tiny"),
        enable_layout_probe=False,
        enable_vlm_review=False,
        save_io=True,
    )
    assert state["status"] == "succeeded"
    assert state["memory_judge_status"] == "applied"
    assert state["retrieved_memory_ids"] == [keep]
    assert len(judge_client.calls) == 1 and len(writer.calls) == 2
    user_message = writer.calls[0][1]["content"]
    assert "Bind a moving label" in user_message
    assert "tracker =" not in user_message and "static formula" not in user_message
    assert state["total_prompt_tokens"] == 104
    assert state["total_completion_tokens"] == 42
    entries = {e.id: e for e in bank.list_entries()}
    assert (entries[keep].hits, entries[keep].used_success) == (1, 1)
    assert (entries[drop].hits, entries[drop].used_success) == (0, 0)
    step = json.loads((tmp_path / "trajectory.json").read_text())["steps"][0]
    assert step["stage"] == "memory_retrieve"
    assert (step["prompt_tokens"], step["completion_tokens"]) == (17, 9)
    assert step["detail"]["memory_judge_status"] == "applied"
    assert {d["id"] for d in step["detail"]["memory_judge_decisions"]} == {keep, drop}
    assert step["io_path"] == "io/step_001_memory_retrieve.json"
    assert json.loads((tmp_path / step["io_path"]).read_text())["raw_response"] == raw


def test_memory_judge_frozen_fallback_keeps_usage(tmp_path: Path) -> None:
    bank = DualChannelMemoryBank(tmp_path / "mem.db")
    key = bank.add_positive("Bubble sort", "Bubble sort swaps", "cell = Square()")
    runner = MagicMock()
    runner.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=tmp_path / "DemoScene.mp4",
        duration_seconds=1,
    )
    state = run_pipeline(
        prompt="Bubble sort swaps",
        output_dir=tmp_path,
        runner=runner,
        llm_client=FakeLLMClient([(CLEAN_CODE, 80, 30)]),
        memory_bank=bank,
        memory_judge=MemoryRelevanceJudge(FakeLLMClient([("not JSON", 13, 5)]), "tiny"),
        enable_layout_probe=False,
        enable_vlm_review=False,
        freeze_memory=True,
    )
    assert state["status"] == "succeeded" and state["memory_judge_status"] == "fallback"
    assert state["retrieved_memory_ids"] == [key]
    assert "cell = Square()" in state["retrieved_memory_context"]
    assert (state["total_prompt_tokens"], state["total_completion_tokens"]) == (93, 35)
    step = state["trace_steps"][0]
    assert step["outcome"] == "fallback" and step["detail"]["fallback_reason"]
    assert step["io_path"] is None
    assert bank.stats()["total_hits"] == 0
    assert bank.list_entries()[0].used_success == 0


def test_judge_timeout_reuses_full_query_without_second_embedding(tmp_path: Path) -> None:
    query = "moving curve tracking slope"
    embed = MagicMock(
        side_effect=lambda text: (
            [1.0, 0.0] if text == query or text.startswith("spring") else [0.1, 0.995]
        )
    )
    bank = DualChannelMemoryBank(tmp_path / "mem.db", embedder=embed)
    key = bank.add_positive("spring", "Use ValueTracker", "value = ValueTracker()")
    for i in range(5):
        bank.add_positive(f"curve {i}", "Use thin lines for improved contrast on many labels")
    expected = bank.retrieve(query, read_only=True)
    assert [entry.id for entry in expected.positives] == [key]
    embed.reset_mock()
    client = MagicMock()
    client.complete.side_effect = TimeoutError("timeout")
    runner = MagicMock()
    runner.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=tmp_path / "DemoScene.mp4",
        duration_seconds=1,
    )
    state = run_pipeline(
        prompt=query,
        output_dir=tmp_path,
        runner=runner,
        llm_client=FakeLLMClient([(CLEAN_CODE, 80, 30)]),
        memory_bank=bank,
        memory_judge=MemoryRelevanceJudge(client, "tiny"),
        enable_layout_probe=False,
        enable_vlm_review=False,
        freeze_memory=True,
    )
    embed.assert_called_once_with(query)
    submitted = json.loads(client.complete.call_args.args[0][1]["content"])["candidates"]
    assert len(submitted) == 5 and key not in {item["id"] for item in submitted}
    assert state["memory_judge_status"] == "fallback"
    assert state["retrieved_memory_ids"] == [key]
    assert state["retrieved_memory_context"] == expected.formatted_context
    assert bank.stats()["total_hits"] == 0
    decisions = state["trace_steps"][0]["detail"]["memory_judge_decisions"]
    assert [d["id"] for d in decisions if d["verdict"] != "drop"] == [key]


@pytest.mark.parametrize(
    ("limit", "raw", "judge_status"),
    [
        (20, '{"decisions":[{"id":1,"verdict":"use_with_code"}]}', "applied"),
        (25, "not json", "fallback"),
        (0, "", "disabled"),
    ],
)
def test_judge_fuse_stops_before_hit_commit_and_first_generation(
    tmp_path: Path, limit: int, raw: str, judge_status: str
) -> None:
    bank = DualChannelMemoryBank(tmp_path / "mem.db")
    bank.add_positive("orbit", "orbit", "Dot()")
    judge = FakeLLMClient([(raw, 18, 7)])
    writer = FakeLLMClient([])
    runner = MagicMock()
    state = run_pipeline(
        prompt="orbit",
        output_dir=tmp_path,
        runner=runner,
        llm_client=writer,
        memory_bank=bank,
        memory_judge=MemoryRelevanceJudge(judge, "tiny"),
        retry_policy=StageRetryPolicy(max_total_tokens=limit),
    )
    used = 25 if limit else 0
    assert len(judge.calls) == (1 if limit else 0)
    assert not writer.calls
    runner.run.assert_not_called()
    assert state["attempt"] == 0 and state["status"] == "failed_max_retries"
    assert state["budget_exhausted_reason"] == f"token_budget_exceeded ({used}/{limit})"
    assert state["total_prompt_tokens"] + state["total_completion_tokens"] == used
    assert state["memory_judge_status"] == judge_status
    assert state["retrieved_memory_ids"] == [] and not state["retrieved_memory_context"]
    entry = bank.list_entries()[0]
    assert (entry.hits, entry.used_fail, entry.used_success) == (0, 0, 0)
    trajectory = json.loads((tmp_path / "trajectory.json").read_text())
    assert [step["stage"] for step in trajectory["steps"]] == ["memory_retrieve"]
    assert trajectory["attribution"]["terminal_failure_category"] == "token_budget_exceeded"


@pytest.mark.parametrize("review", [True, False])
def test_writer_uses_remaining_budget_without_extra_model_calls(
    tmp_path: Path, review: bool
) -> None:
    bank = DualChannelMemoryBank(tmp_path / "mem.db")
    bank.add_positive("orbit", "orbit")
    judge = FakeLLMClient([('{"decisions":[{"id":1,"verdict":"use_rule_only"}]}', 18, 7)])
    writer = FakeLLMClient([(CLEAN_CODE, 10, 5)])
    runner = MagicMock()
    runner.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=tmp_path / "DemoScene.mp4",
        duration_seconds=1,
    )
    reviewer = MagicMock()
    state = run_pipeline(
        prompt="orbit",
        output_dir=tmp_path,
        runner=runner,
        llm_client=writer,
        memory_bank=bank,
        enable_layout_probe=False,
        enable_vlm_review=review,
        vlm_reviewer=reviewer,
        memory_judge=MemoryRelevanceJudge(judge, "tiny"),
        retry_policy=StageRetryPolicy(max_total_tokens=40),
    )
    assert len(writer.calls) == 1
    assert bank.stats()["total_hits"] == 1
    reviewer.review.assert_not_called()
    assert state["status"] == ("failed_max_retries" if review else "succeeded")
    assert state["trace_steps"][-1]["stage"] == "distill_memory"
    assert state["trace_steps"][-1]["outcome"] == "skip"
