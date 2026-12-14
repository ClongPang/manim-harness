"""Candidate retrieval, batch decisions and deterministic fallback."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from manim_harness import cli
from manim_harness.config import Settings
from manim_harness.memory import (
    CandidateMemory,
    DualChannelMemoryBank,
    MemoryEntry,
    MemoryRelevanceJudge,
)


def candidate(key: int, gate: float, *, negative: bool = False) -> CandidateMemory:
    return CandidateMemory(
        entry=MemoryEntry(
            id=key,
            channel="negative" if negative else "positive",
            topic="Spring motion",
            rule_or_pattern="Bind the label to ValueTracker",
            code_snippet="t = ValueTracker(0)" + " " * 180,
            created_at="2026-01-01",
        ),
        gate_relevance=gate,
        rank_score=0.9,
    )


def test_batch_reuses_low_similarity_code_and_commits_only_selected(tmp_path: Path) -> None:
    bank = DualChannelMemoryBank(tmp_path / "mem.db")
    code = "tracker = ValueTracker(0)" + " " * 160 + "# full snippet"
    keep = bank.add_positive("Spring motion", "Bind labels to a ValueTracker", code)
    drop = bank.add_positive("Tangent", "Show a static tangent equation")
    pitfall = bank.add_negative("Tangent", "LAYOUT", "Offset labels", "bad code")
    prompt = "Animate a moving tangent using ValueTracker"
    pos, neg = bank.retrieve_candidates(prompt)
    assert {c.entry.id for c in pos} == {keep, drop}
    assert bank.stats()["total_hits"] == 0
    client = Mock()
    response = json.dumps(
        {
            "decisions": [
                {"id": keep, "verdict": "use_with_code", "reason": "可复用参数更新"},
                {"id": drop, "verdict": "drop", "reason": "静态公式"},
                {"id": pitfall, "verdict": "use_with_code", "reason": "标签防重叠"},
                {"id": 999, "verdict": "use_with_code"},
            ]
        }
    )
    client.complete.return_value = (f"```json\n{response}\n```", 80, 12)
    result = MemoryRelevanceJudge(client, "judge").filter_candidates(prompt, pos, neg)
    assert result.status == "applied"
    client.complete.assert_called_once()
    sent = json.loads(client.complete.call_args.args[0][1]["content"])
    assert len(sent["candidates"]) == 3
    assert next(c for c in sent["candidates"] if c["id"] == keep)["code_snippet"] == code[:160]
    assert {d.id: d.verdict for d in result.decisions} == {
        keep: "use_with_code",
        drop: "drop",
        pitfall: "use_rule_only",
    }
    retrieved = bank.format_and_commit_retrieval(result.accepted_pos, result.accepted_neg)
    assert code in retrieved.formatted_context
    assert "bad code" not in retrieved.formatted_context
    assert "static" not in retrieved.formatted_context
    assert {e.id: e.hits for e in bank.list_entries()} == {keep: 1, drop: 0, pitfall: 1}


def test_budget_prefers_code_then_coarse_order_and_drops_missing() -> None:
    pos = [candidate(i, 0.1) for i in range(1, 6)]
    neg = [candidate(i, 0.3, negative=True) for i in range(6, 10)]
    client = Mock()
    client.complete.return_value = (
        json.dumps(
            {
                "decisions": [
                    {"id": i, "verdict": "use_with_code" if i in (2, 3, 4) else "use_rule_only"}
                    for i in (9, 8, 7, 6, 4, 3, 2, 1)
                ]
            }
        ),
        10,
        20,
    )
    result = MemoryRelevanceJudge(client, "judge").filter_candidates("Tangent", pos, neg)
    assert [(e.id, code) for e, code in result.accepted_pos] == [(2, True), (3, True)]
    assert [e.id for e, _ in result.accepted_neg] == [6, 7, 8]
    assert result.decisions[4].verdict == "drop"


@pytest.mark.parametrize("response", [TimeoutError("timeout"), "bad json", '{"decisions":{}}'])
def test_fallback_gates_and_usage(response: str | Exception) -> None:
    client = Mock()
    if isinstance(response, Exception):
        client.complete.side_effect = response
    else:
        client.complete.return_value = (response, 51, 7)
    pos = [candidate(1, 0.24), candidate(2, 0.25), candidate(3, 0.45)]
    result = MemoryRelevanceJudge(client, "judge").filter_candidates(
        "Tangent", pos, [candidate(4, 0.9, negative=True)]
    )
    assert result.status == "fallback" and result.fallback_reason
    assert [(e.id, code) for e, code in result.accepted_pos] == [(2, False), (3, True)]
    assert result.accepted_neg[0][1] is False
    expected = (0, 0) if isinstance(response, Exception) else (51, 7)
    assert (result.prompt_tokens, result.completion_tokens) == expected


def test_empty_lexical_batch_skips_client(tmp_path: Path) -> None:
    bank = DualChannelMemoryBank(tmp_path / "mem.db")
    bank.add_positive("Bubble sort", "Swap squares")
    client = Mock()
    result = MemoryRelevanceJudge(client, "judge").filter_candidates(
        "Pendulum", *bank.retrieve_candidates("Pendulum")
    )
    assert result.status == "skipped_empty"
    client.complete.assert_not_called()


def test_shared_embedding_and_rrf(tmp_path: Path) -> None:
    embed = Mock(return_value=[1.0, 0.0])
    index = Mock()
    bank = DualChannelMemoryBank(tmp_path / "mem.db", embedder=embed, vector_index=index)
    both = bank.add_positive("Tangent", "Use a tracker")
    dense = bank.add_positive("Spring", "Use a dot")
    weak = bank.add_negative("Unrelated", "RENDER", "Avoid empty groups")
    index.count.return_value = 3
    index.search.return_value = {dense: 0.95, both: 0.6, weak: 0.04}
    embed.reset_mock()
    pos, neg = bank.retrieve_candidates("Tangent")
    embed.assert_called_once_with("Tangent")
    assert [c.entry.id for c in pos] == [both, dense]
    assert pos[0].rank_score > pos[1].rank_score
    assert neg == []


def test_judge_policy_is_independent() -> None:
    settings = Settings(memory_judge_enabled=False, memory_judge_model="", llm_model="writer")
    gateway = settings.build_model_gateway()
    assert settings.build_memory_judge(gateway) is None
    judge = settings.build_memory_judge(gateway, enabled=True)
    assert judge.model == "writer"
    client = judge.llm_client
    assert client.gateway is gateway and client.temperature == 0
    assert client.retry_policy.max_retries == 1
    assert client.retry_policy.timeout == 20
    assert client.retry_policy.base_delay == 1
    assert gateway.chat_policy.timeout == settings.llm_api_timeout


def test_eval_judge_flags_snapshot_and_resume(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MEMORY_JUDGE_ENABLED", "false")
    monkeypatch.setenv("MEMORY_JUDGE_MODEL", "tiny-judge")
    monkeypatch.setenv("MEMORY_COARSE_TOP_K_POS", "4")
    monkeypatch.setattr(cli, "_require_docker_ready", lambda _: None)
    pipeline = Mock(return_value={"status": "succeeded", "attempt": 1, "history": []})
    monkeypatch.setattr("manim_harness.eval.runner.run_pipeline", pipeline)
    args = [
        "eval",
        "--no-vlm",
        "--limit",
        "1",
        "--run-name",
        "batch",
        "--out",
        str(tmp_path),
        "--memory-db",
        str(tmp_path / "mem.db"),
        "--freeze-memory",
    ]
    runner = CliRunner()
    result = runner.invoke(cli.app, [*args, "--memory-judge"])
    assert result.exit_code == 0, result.output
    judge = pipeline.call_args.kwargs["memory_judge"]
    assert judge.model == "tiny-judge"
    assert pipeline.call_args.kwargs["memory_coarse_top_k_pos"] == 4
    cfg = json.loads((tmp_path / "batch/run_meta.json").read_text())["config_snapshot"]
    assert cfg["memory_judge_enabled"] is True
    assert cfg["memory_judge_prompt_hash"] == judge.prompt_hash
    assert cfg["memory_coarse_top_k_pos"] == 4
    result = runner.invoke(cli.app, [*args, "--no-memory-judge", "--resume"])
    assert result.exit_code != 0 and "config_snapshot changed" in result.output


@pytest.mark.parametrize("minority", ["positive", "negative"])
def test_faiss_channel_shortlist_is_independent(tmp_path: Path, minority: str) -> None:
    def embed(text: str) -> list[float]:
        return [0.8, 0.6] if text.startswith("rare") else [1.0, 0.0]

    bank = DualChannelMemoryBank(tmp_path / "mem.db", embedder=embed)
    if minority == "negative":
        key = bank.add_negative("rare", "LAYOUT", "Offset labels")
        for i in range(30):
            bank.add_positive("spring", f"Use tracker {i}")
    else:
        key = bank.add_positive("rare", "Offset labels")
        for i in range(30):
            bank.add_negative("spring", "LAYOUT", f"Use tracker {i}")

    pos, neg = bank.retrieve_candidates("tangent")
    channel = pos if minority == "positive" else neg
    assert [c.entry.id for c in channel] == [key]
    assert channel[0].gate_relevance == pytest.approx(0.8)


def test_disabled_uses_original_gates_and_hybrid_order(tmp_path: Path) -> None:
    index = Mock()
    bank = DualChannelMemoryBank(tmp_path / "mem.db", embedder=lambda _: [1.0], vector_index=index)
    weak = bank.add_positive("bubble sort", "bubble sort swaps", "weak()")
    rule = bank.add_positive("bubble sort", "bubble sort labels", "rule()")
    strong = bank.add_positive("spring", "Use a tracker", "strong()")
    index.count.return_value = 3
    index.search.return_value = {weak: 0.2, rule: 0.3, strong: 0.9}
    query = "bubble sort"
    pos, _ = bank.retrieve_candidates(query)
    assert weak in {c.entry.id for c in pos}
    assert pos[0].entry.id != strong
    original = bank.retrieve(query, read_only=True)
    assert [e.id for e in original.positives] == [strong, rule]
    assert "strong()" in original.formatted_context
    assert "weak()" not in original.formatted_context and "rule()" not in original.formatted_context


def test_invalid_or_conflicting_verdict_is_local_to_one_id() -> None:
    client = Mock()
    client.complete.return_value = (
        json.dumps(
            {
                "decisions": [
                    {"id": 1, "verdict": "drop"},
                    {"id": 999, "verdict": "unexpected"},
                    {"id": 2, "verdict": "use_rule_only"},
                    {"id": 3, "verdict": "drop"},
                    {"id": 3, "verdict": "use_with_code"},
                    {"id": 4, "verdict": "unknown"},
                    {"id": 5, "verdict": "use_with_code"},
                    {"id": 5, "verdict": "drop"},
                    {"id": 5, "verdict": "use_with_code"},
                    {"id": True, "verdict": "use_with_code"},
                    None,
                ]
            }
        ),
        20,
        5,
    )
    result = MemoryRelevanceJudge(client, "judge").filter_candidates(
        "Tangent", [candidate(i, 0.9) for i in range(1, 6)], []
    )
    assert result.status == "applied"
    assert [(e.id, code) for e, code in result.accepted_pos] == [(2, False)]
    assert [d.verdict for d in result.decisions] == [
        "drop",
        "use_rule_only",
        "drop",
        "drop",
        "drop",
    ]


@pytest.mark.parametrize(("num_neg", "sent_pos"), [(0, 10), (2, 8), (12, 5)])
def test_judge_never_sends_more_than_ten_candidates(num_neg: int, sent_pos: int) -> None:
    client = Mock()
    client.complete.return_value = ('{"decisions":[{"id":12,"verdict":"use_with_code"}]}', 10, 3)
    result = MemoryRelevanceJudge(client, "judge").filter_candidates(
        "Tangent",
        [candidate(i, 0.9) for i in range(1, 13)],
        [candidate(i + 20, 0.9, negative=True) for i in range(num_neg)],
    )
    client.complete.assert_called_once()
    sent = json.loads(client.complete.call_args.args[0][1]["content"])["candidates"]
    assert len(sent) == 10
    assert sum(item["channel"] == "positive" for item in sent) == sent_pos
    assert not result.accepted_pos


def test_batch_limit_does_not_truncate_standalone_fallback() -> None:
    client = Mock()
    client.complete.side_effect = TimeoutError()
    pos = [candidate(i, 0.1) for i in range(10)] + [candidate(11, 0.9)]
    result = MemoryRelevanceJudge(client, "judge").filter_candidates("Tangent", pos, [])
    assert result.status == "fallback"
    assert [(entry.id, code) for entry, code in result.accepted_pos] == [(11, True)]


def test_eval_resume_allows_judge_timeout_and_unused_coarse_changes(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("MEMORY_JUDGE_ENABLED", "false")
    monkeypatch.setenv("MEMORY_JUDGE_MODEL", "tiny-judge")
    monkeypatch.setenv("MEMORY_JUDGE_TIMEOUT", "10.0")
    monkeypatch.setenv("MEMORY_COARSE_TOP_K_POS", "4")
    monkeypatch.setattr(cli, "_require_docker_ready", lambda _: None)
    pipeline = Mock(return_value={"status": "succeeded", "attempt": 1, "history": []})
    monkeypatch.setattr("manim_harness.eval.runner.run_pipeline", pipeline)
    base_args = [
        "eval",
        "--no-vlm",
        "--limit",
        "1",
        "--out",
        str(tmp_path),
        "--memory-db",
        str(tmp_path / "mem.db"),
        "--freeze-memory",
    ]
    runner = CliRunner()

    # 1) Judge enabled: changing MEMORY_JUDGE_TIMEOUT should not block --resume
    res_on = runner.invoke(cli.app, [*base_args, "--run-name", "run_on", "--memory-judge"])
    assert res_on.exit_code == 0, res_on.output
    monkeypatch.setenv("MEMORY_JUDGE_TIMEOUT", "35.0")
    res_on_resume = runner.invoke(
        cli.app, [*base_args, "--run-name", "run_on", "--memory-judge", "--resume"]
    )
    assert res_on_resume.exit_code == 0, res_on_resume.output

    # 2) Judge disabled: coarse keys are None and changing MEMORY_COARSE_TOP_K_POS does not block --resume
    res_off = runner.invoke(cli.app, [*base_args, "--run-name", "run_off", "--no-memory-judge"])
    assert res_off.exit_code == 0, res_off.output
    cfg_off = json.loads((tmp_path / "run_off/run_meta.json").read_text())["config_snapshot"]
    assert cfg_off["memory_judge_enabled"] is False
    assert cfg_off["memory_coarse_top_k_pos"] is None
    assert cfg_off["memory_coarse_top_k_neg"] is None
    assert cfg_off["memory_coarse_min_relevance"] is None

    monkeypatch.setenv("MEMORY_COARSE_TOP_K_POS", "9")
    res_off_resume = runner.invoke(
        cli.app, [*base_args, "--run-name", "run_off", "--no-memory-judge", "--resume"]
    )
    assert res_off_resume.exit_code == 0, res_off_resume.output
