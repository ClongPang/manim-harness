"""Tests for 3-layer decoupled retry governance (L1 ModelGateway, L2 Stage, L3 RunBudget)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import litellm
import pytest

from manim_harness.agent.graph import LiteLLMClient, StageRetryPolicy, run_pipeline
from manim_harness.llm import ModelGateway, TransportRetryPolicy, execute_with_retry
from manim_harness.memory.models import LiteLLMEmbedder
from manim_harness.sandbox.docker_runner import SandboxResult
from manim_harness.verify.layout_probe import LayoutProbeResult
from manim_harness.verify.vlm_reviewer import VLMReviewResult

BROKEN_CODE = """```python
from manim import *

class DemoScene(Scene):
    def construct(self):
        self.play(ShowCreation(Circle()))
```"""

CLEAN_CODE = """```python
from manim import *

class DemoScene(Scene):
    def construct(self):
        self.play(Create(Circle()))
```"""


class FakeLLMClient:
    def __init__(self, responses: list[tuple[str, int, int]]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]], model: str) -> tuple[str, int, int]:
        self.calls.append(messages)
        return self._responses.pop(0)


def test_transport_retry_policy_backoff_and_non_retryable_fail_fast() -> None:
    delays: list[float] = []
    calls = 0

    def flaky_call() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise RuntimeError("429 rate limit")
        return "ok"

    policy = TransportRetryPolicy(max_retries=3, base_delay=1.5, max_delay=2.0, jitter=0.0)
    res, attempts = execute_with_retry(
        flaky_call,
        policy=policy,
        operation="chat",
        sleep_fn=delays.append,
    )
    assert res == "ok"
    assert attempts == 3
    assert delays == [1.5, 2.0]  # second backoff capped at max_delay=2.0

    auth_calls = 0

    def auth_fail() -> str:
        nonlocal auth_calls
        auth_calls += 1
        raise litellm.AuthenticationError(
            message="invalid key",
            llm_provider="openai",
            model="gpt-4o",
        )

    with pytest.raises(litellm.AuthenticationError):
        execute_with_retry(auth_fail, policy=policy, operation="chat", sleep_fn=delays.append)
    assert auth_calls == 1

    balance_calls = 0

    def balance_fail() -> str:
        nonlocal balance_calls
        balance_calls += 1
        raise RuntimeError("Insufficient Balance")

    with pytest.raises(RuntimeError, match="Insufficient Balance"):
        execute_with_retry(balance_fail, policy=policy, operation="chat", sleep_fn=delays.append)
    assert balance_calls == 1


def test_model_gateway_modalities_telemetry_and_bounded_deque(monkeypatch) -> None:
    gateway = ModelGateway(
        chat_policy=TransportRetryPolicy(max_retries=2, base_delay=0.0, timeout=10.0),
        vision_policy=TransportRetryPolicy(max_retries=1, base_delay=0.0, timeout=10.0),
        embedding_policy=TransportRetryPolicy(max_retries=2, base_delay=0.0, timeout=10.0),
        max_telemetry=2,
    )

    chat_calls = 0

    def fake_completion(**kwargs):
        nonlocal chat_calls
        chat_calls += 1
        assert kwargs["timeout"] == 10.0  # LiteLLMClient(gateway=...) must respect gateway policy!
        if chat_calls == 1:
            raise RuntimeError("temporary reset")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="hello"))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )

    emb_calls = 0

    def fake_embedding(**kwargs):
        nonlocal emb_calls
        emb_calls += 1
        if emb_calls == 1:
            raise RuntimeError("transient embedding timeout")
        return SimpleNamespace(
            data=[{"embedding": [0.1, 0.2, 0.3]}],
            usage=SimpleNamespace(prompt_tokens=4),
        )

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "embedding", fake_embedding)

    client = LiteLLMClient(gateway=gateway)
    text, p_toks, c_toks = client.complete([{"role": "user", "content": "hi"}], "deepseek/deepseek-chat")
    assert (text, p_toks, c_toks) == ("hello", 10, 5)

    v_text, _, _ = gateway.vision(
        [{"role": "user", "content": "check"}],
        "openai/qwen3.8-flash",
        api_key="sk-test",
    )
    assert v_text == "hello"

    embedder = LiteLLMEmbedder(
        model="openai/text-embedding-v3",
        api_key="sk-test",
        gateway=gateway,
    )
    vec = embedder("gradient descent")
    assert vec == [0.1, 0.2, 0.3]

    # Deque is bounded to max_telemetry=2, while O(1) stats retain all 3 calls
    assert len(gateway.telemetry) == 2
    stats = gateway.stats()
    assert stats["total_calls"] == 3
    assert stats["total_retries"] == 2
    assert stats["total_prompt_tokens"] == 24
    assert stats["total_completion_tokens"] == 10
    assert stats["by_operation"]["chat"]["retries"] == 1
    assert stats["by_operation"]["embedding"]["retries"] == 1

    # Fail-fast AuthenticationError must record attempts=1 (0 retries), not max_retries+1
    def fake_auth_fail(**kwargs):
        raise litellm.AuthenticationError(
            message="bad key",
            llm_provider="openai",
            model="gpt-4o",
        )

    monkeypatch.setattr(litellm, "completion", fake_auth_fail)
    with pytest.raises(litellm.AuthenticationError):
        gateway.chat([{"role": "user", "content": "hi"}], "deepseek/deepseek-chat")

    last_rec = gateway.telemetry[-1]
    assert last_rec.succeeded is False
    assert last_rec.attempts == 1
    assert gateway.stats()["total_retries"] == 2  # unchanged after fail-fast!


def test_stage_retry_policy_prevents_precheck_from_starving_render(tmp_path: Path) -> None:
    # precheck_max_retries=2 allows 2 precheck retries (fails twice, fixes on attempt 3),
    # then render fails once (within render_max_retries=2), fixes, and passes VLM!
    llm = FakeLLMClient(
        [
            (BROKEN_CODE, 50, 20),
            (BROKEN_CODE, 50, 20),
            (CLEAN_CODE, 60, 25),
            (CLEAN_CODE, 60, 25),
        ]
    )
    runner = MagicMock()
    video = tmp_path / "DemoScene.mp4"
    runner.run.side_effect = [
        SandboxResult(
            success=False,
            exit_code=1,
            error_summary="RuntimeError: temporary failure",
            duration_seconds=1.0,
        ),
        SandboxResult(
            success=True,
            exit_code=0,
            video_path=video,
            duration_seconds=1.2,
            layout_probe=LayoutProbeResult(passed=True, frames_checked=1, violations=[]),
        ),
    ]
    vlm = MagicMock()
    vlm.review.return_value = VLMReviewResult(
        passed=True,
        score=9,
        prompt_tokens=100,
        completion_tokens=20,
    )

    policy = StageRetryPolicy(
        max_total_attempts=6,
        precheck_max_retries=2,
        render_max_retries=2,
        vlm_max_retries=2,
    )
    state = run_pipeline(
        prompt="Draw a circle",
        output_dir=tmp_path,
        runner=runner,
        llm_client=llm,
        vlm_reviewer=vlm,
        enable_precheck=True,
        enable_layout_probe=True,
        enable_vlm_review=True,
        retry_policy=policy,
    )

    assert state["status"] == "succeeded"
    assert state["attempt"] == 4
    assert state["precheck_catches"] == 2
    assert state["stage_failures"] == {"precheck": 2, "render": 1}
    assert state["budget_exhausted_reason"] == ""
    assert runner.run.call_count == 2
    assert vlm.review.call_count == 1


def test_stage_retry_policy_enforces_stage_limit_and_token_fuse(tmp_path: Path) -> None:
    # 1) precheck_max_retries=2 allows 2 retries (attempts 1 & 2) and fuses on 3rd failure
    llm1 = FakeLLMClient([(BROKEN_CODE, 40, 10), (BROKEN_CODE, 40, 10), (BROKEN_CODE, 40, 10)])
    runner1 = MagicMock()
    state1 = run_pipeline(
        prompt="Draw a circle",
        output_dir=tmp_path / "stage_cap",
        runner=runner1,
        llm_client=llm1,
        enable_precheck=True,
        retry_policy=StageRetryPolicy(max_total_attempts=6, precheck_max_retries=2),
    )
    assert state1["status"] == "failed_max_retries"
    assert state1["attempt"] == 3
    assert "precheck_retry_budget_exhausted (2/2 retries)" in state1["budget_exhausted_reason"]
    assert runner1.run.call_count == 0

    # 2) decoupled_default() allows 1 duration retry (failure 1 allowed, failure 2 denied)
    default_policy = StageRetryPolicy.decoupled_default()
    assert default_policy.can_retry(stage="duration", stage_failures=1, total_attempts=1) == (True, "")
    allowed2, reason2 = default_policy.can_retry(stage="duration", stage_failures=2, total_attempts=2)
    assert allowed2 is False
    assert "duration_retry_budget_exhausted (1/1 retries)" in reason2

    # 3) L3 global token fuse trips after VLM review exceeds max_total_tokens=200
    llm2 = FakeLLMClient([(CLEAN_CODE, 100, 40)])
    runner2 = MagicMock()
    video2 = tmp_path / "tok_cap" / "DemoScene.mp4"
    runner2.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=video2,
        duration_seconds=1.0,
        layout_probe=LayoutProbeResult(passed=True, frames_checked=1, violations=[]),
    )
    vlm2 = MagicMock()
    vlm2.review.return_value = VLMReviewResult(
        passed=False,
        score=5,
        issues=["Needs label"],
        prompt_tokens=80,
        completion_tokens=20,
        formatted_feedback="VLM rejected",
    )

    state2 = run_pipeline(
        prompt="Draw a circle",
        output_dir=tmp_path / "tok_cap",
        runner=runner2,
        llm_client=llm2,
        vlm_reviewer=vlm2,
        enable_precheck=True,
        enable_layout_probe=True,
        enable_vlm_review=True,
        retry_policy=StageRetryPolicy(max_total_attempts=5, max_total_tokens=200),
    )
    assert state2["status"] == "failed_max_retries"
    assert "token_budget_exceeded (240/200)" in state2["budget_exhausted_reason"]

    trace = json.loads((tmp_path / "tok_cap" / "trace.json").read_text(encoding="utf-8"))
    assert trace["stage_failures"] == {"vlm": 1}
    assert "token_budget_exceeded" in trace["budget_exhausted_reason"]


def test_litellm_client_forwards_optional_api_key_and_base(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, object]] = []

    def fake_completion(**kwargs: object) -> SimpleNamespace:
        captured.append(dict(kwargs))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1),
        )

    monkeypatch.setattr(litellm, "completion", fake_completion)

    gw = ModelGateway()
    custom_client = LiteLLMClient(
        gateway=gw,
        api_key="k",
        api_base="https://example.com/v1",
    )
    text, p_toks, c_toks = custom_client.complete([{"role": "user", "content": "hi"}], "openai/test")
    assert (text, p_toks, c_toks) == ("ok", 3, 1)
    assert captured[0]["api_key"] == "k"
    assert captured[0]["api_base"] == "https://example.com/v1"

    default_client = LiteLLMClient(gateway=gw)
    default_client.complete([{"role": "user", "content": "hi"}], "deepseek/deepseek-chat")
    assert "api_key" not in captured[1]
    assert "api_base" not in captured[1]
