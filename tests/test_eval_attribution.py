"""Run identity, structured trajectory, independent grading, and comparison semantics."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from manim_harness.agent.graph import run_pipeline
from manim_harness.agent.nodes import GraphRuntimeConfig, HarnessNodeSet
from manim_harness.agent.trajectory import (
    TaskTrajectory,
    TraceStep,
    TrajectoryAttribution,
    classify_failure,
    write_task_trajectory,
)
from manim_harness.eval import run_meta
from manim_harness.eval.judge import grade_summary_with_vlm
from manim_harness.eval.metrics import build_eval_summary
from manim_harness.eval.models import BenchmarkTask, TaskEvalResult
from manim_harness.eval.reporting import render_run_comparison_markdown
from manim_harness.eval.runner import run_benchmark
from manim_harness.llm.gateway import ModelGateway, gateway_call_context
from manim_harness.llm.policy import CallTelemetry
from manim_harness.precheck.ast_checker import ManimASTPrechecker
from manim_harness.sandbox.docker_runner import DockerSandboxRunner, SandboxConfig, SandboxResult
from manim_harness.verify.vlm_reviewer import VLMReviewResult


def _task(tid: str = "t1", prompt: str = "Draw a circle") -> BenchmarkTask:
    return BenchmarkTask(id=tid, difficulty="easy", category="geometry", prompt=prompt)


def test_run_contract_and_resume(tmp_path: Path) -> None:
    runner = DockerSandboxRunner(SandboxConfig())
    calls: list[str] = []

    def pipeline(**kwargs):
        calls.append(kwargs["prompt"])
        return {"status": "succeeded", "attempt": 1, "history": []}

    args = {
        "tasks": [_task()],
        "output_dir": tmp_path,
        "runner": runner,
        "model": "m",
        "run_id": "named",
        "pipeline_fn": pipeline,
        "config_snapshot": {"enable_vlm_review": True},
    }
    first = run_benchmark(**args)
    assert first.run_id == "named"
    assert (tmp_path / "named" / "run_meta.json").is_file()
    with pytest.raises(FileExistsError):
        run_benchmark(**args)
    calls.clear()
    resumed = run_benchmark(**args, resume=True)
    assert resumed.passed_count == 1 and calls == []
    with pytest.raises(ValueError, match="config_snapshot"):
        run_benchmark(**{**args, "config_snapshot": {"enable_vlm_review": False}}, resume=True)
    with pytest.raises(ValueError, match="tasks_content_hash"):
        run_benchmark(**{**args, "tasks": [_task(prompt="Different prompt")]}, resume=True)


def test_resume_archives_failed_session_and_keeps_costs(tmp_path: Path) -> None:
    calls = 0

    def pipeline(**kwargs):
        nonlocal calls
        calls += 1
        task_dir = kwargs["output_dir"]
        (task_dir / "attempts").mkdir(parents=True)
        (task_dir / "attempts" / "attempt_1.py").write_text(f"session = {calls}")
        failed = calls == 1
        write_task_trajectory(
            task_dir,
            TaskTrajectory(
                task_id="t1",
                prompt="Draw a circle",
                model="m",
                status="error" if failed else "succeeded",
                attempts=1,
                steps=[
                    TraceStep(
                        step_index=1,
                        attempt=1,
                        stage="generate" if failed else "render",
                        outcome="fail" if failed else "pass",
                        error_category="infra_or_llm" if failed else None,
                        duration_ms=100,
                        prompt_tokens=10 if failed else 0,
                        completion_tokens=5 if failed else 0,
                    )
                ],
            ),
        )
        if failed:
            raise RuntimeError("temporary transport failure")
        return {"status": "succeeded", "attempt": 1, "history": []}

    args = {
        "tasks": [_task()],
        "output_dir": tmp_path,
        "runner": DockerSandboxRunner(SandboxConfig()),
        "model": "m",
        "run_id": "retry_run",
        "pipeline_fn": pipeline,
    }
    first = run_benchmark(**args)
    assert first.results[0].prompt_tokens == 10
    resumed = run_benchmark(**args, resume=True)
    result = resumed.results[0]
    assert result.passed and not result.passed_at_1 and result.attempts == 2
    assert result.prompt_tokens == 10 and result.completion_tokens == 5
    assert result.previous_trajectory_paths
    prior = tmp_path / "retry_run" / result.previous_trajectory_paths[0]
    assert prior.is_file()
    assert (prior.parent / "attempts" / "attempt_1.py").read_text() == "session = 1"
    assert (
        tmp_path / "retry_run" / "t1" / "attempts" / "attempt_1.py"
    ).read_text() == "session = 2"
    assert result.attribution and "generate" in result.attribution.recovered_stages


def test_resume_code_drift_requires_explicit_audit(tmp_path: Path, monkeypatch) -> None:
    args = {
        "tasks": [_task()],
        "output_dir": tmp_path,
        "runner": DockerSandboxRunner(SandboxConfig()),
        "model": "m",
        "run_id": "drift_run",
        "pipeline_fn": lambda **_: {"status": "succeeded", "attempt": 1, "history": []},
    }
    first = run_benchmark(**args)
    monkeypatch.setattr(run_meta, "git_identity", lambda: ("newsha", "changed"))
    with pytest.raises(ValueError, match="code identity changed"):
        run_benchmark(**args, resume=True)
    resumed = run_benchmark(**args, resume=True, allow_code_drift=True)
    assert resumed.code_identities == [*first.code_identities, "newsha:changed"]
    meta = json.loads((tmp_path / "drift_run" / "run_meta.json").read_text())
    assert meta["resumed_git_shas"] == ["newsha"]


def test_exception_video_remains_eligible_for_offline_judge(tmp_path: Path) -> None:
    def pipeline(**kwargs):
        task_dir = kwargs["output_dir"]
        task_dir.mkdir(parents=True)
        video = task_dir / "Demo.mp4"
        video.write_bytes(b"video")
        write_task_trajectory(
            task_dir,
            TaskTrajectory(
                task_id="t1",
                prompt="Draw a circle",
                model="m",
                status="error",
                video_path=str(video),
                steps=[
                    TraceStep(
                        step_index=1,
                        attempt=1,
                        stage="vlm_review",
                        outcome="fail",
                        error_category="infra_or_llm",
                    )
                ],
            ),
        )
        raise RuntimeError("vision transport failed")

    summary = run_benchmark(
        tasks=[_task()],
        output_dir=tmp_path,
        runner=DockerSandboxRunner(SandboxConfig()),
        model="m",
        run_id="video_error",
        pipeline_fn=pipeline,
    )
    result = summary.results[0]
    assert result.status == "error" and result.video_path and result.render_passed
    reviewer = MagicMock(model="independent", min_score=7, judge_protocol_hash="protocol")
    reviewer.review.return_value = VLMReviewResult(passed=True, score=8)
    graded = grade_summary_with_vlm(summary, {"t1": _task()}, reviewer, tmp_path / "video_error")
    assert reviewer.review.call_count == 1
    assert graded.visual_pass_rate == 1.0


class _LLM:
    def __init__(self, responses: list[str] | None = None, error: Exception | None = None):
        self.responses = responses or []
        self.error = error

    def complete(self, _messages, _model):
        if self.error:
            raise self.error
        return self.responses.pop(0), 10, 5


def test_trajectory_records_repair_and_code_snapshots(tmp_path: Path) -> None:
    runner = MagicMock()
    video = tmp_path / "Demo.mp4"
    video.write_bytes(b"video")
    runner.run.side_effect = [
        SandboxResult(success=False, exit_code=1, error_summary="NameError: bad symbol"),
        SandboxResult(success=True, exit_code=0, video_path=video),
    ]
    state = run_pipeline(
        "Draw a circle",
        tmp_path,
        runner,
        llm_client=_LLM(["class Demo: pass", "class Demo: fixed = True"]),
        enable_precheck=False,
        enable_layout_probe=False,
        enable_vlm_review=False,
        enable_memory=False,
        save_io=True,
    )
    trajectory = TaskTrajectory.model_validate_json((tmp_path / "trajectory.json").read_text())
    assert state["status"] == "succeeded"
    assert [s.stage for s in trajectory.steps].count("fix") == 1
    assert "render" in trajectory.attribution.recovered_stages
    assert (tmp_path / "attempts" / "attempt_1.py").is_file()
    assert (tmp_path / "attempts" / "attempt_2.py").is_file()
    assert (tmp_path / "attempts" / "attempt_1.py").read_text() != (
        tmp_path / "attempts" / "attempt_2.py"
    ).read_text()
    assert len(list((tmp_path / "io").glob("*.json"))) == 2


def test_exception_and_missing_probe_have_trajectories(tmp_path: Path) -> None:
    runner = MagicMock()
    with pytest.raises(RuntimeError, match="rate limit"):
        run_pipeline(
            "Draw a circle",
            tmp_path / "error",
            runner,
            llm_client=_LLM(error=RuntimeError("rate limit")),
            enable_memory=False,
        )
    failed = TaskTrajectory.model_validate_json(
        (tmp_path / "error" / "trajectory.json").read_text()
    )
    assert failed.status == "error"
    assert failed.steps[-1].stage == "generate"
    assert failed.steps[-1].error_category == "infra_or_llm"

    video = tmp_path / "probe" / "Demo.mp4"
    video.parent.mkdir()
    video.write_bytes(b"video")
    runner.run.return_value = SandboxResult(
        success=True, exit_code=0, video_path=video, layout_probe_missing=True
    )
    state = run_pipeline(
        "Draw a circle",
        video.parent,
        runner,
        llm_client=_LLM(["class Demo: pass"]),
        enable_precheck=False,
        enable_layout_probe=True,
        enable_vlm_review=False,
        enable_memory=False,
    )
    missing = TaskTrajectory.model_validate_json((video.parent / "trajectory.json").read_text())
    assert state["status"] == "failed_max_retries"
    assert missing.visual_status == "ungraded"
    assert missing.attribution.terminal_failure_category == "infra_or_llm"
    assert missing.attribution.terminal_failure_stage == "layout_probe"


def test_duration_overflow_stays_failed_when_retry_budget_exhausted(
    tmp_path: Path, monkeypatch
) -> None:
    import manim_harness.agent.nodes as node_module

    video = tmp_path / "Demo.mp4"
    video.write_bytes(b"video")
    runner = MagicMock()
    runner.config.image = "test-sandbox"
    runner.run.return_value = SandboxResult(success=True, exit_code=0, video_path=video)
    monkeypatch.setattr(node_module, "probe_media_duration", lambda *a, **kw: 2.0)
    nodes = HarnessNodeSet(
        runner=runner,
        llm_client=MagicMock(),
        prechecker=ManimASTPrechecker(),
        vlm_reviewer=MagicMock(),
        memory_bank=None,
        config=GraphRuntimeConfig(
            enable_layout_probe=False, enable_vlm_review=False, enable_memory=False
        ),
    )
    out = nodes.render(
        {
            "current_code": "class Demo: pass",
            "output_dir": str(tmp_path),
            "enable_layout_probe": False,
            "enable_vlm_review": False,
            "attempt": 0,
            "max_retries": 1,
            "target_duration_sec": 10.0,
            "history": [],
        }
    )
    assert out["status"] == "failed_max_retries"
    assert out["duration_failed"] is True
    assert out["budget_exhausted_reason"]


@pytest.mark.parametrize(
    "stage,error,expected",
    [
        ("precheck", "SyntaxError", "ast_precheck"),
        ("render", "dvisvgm failed", "latex_compile"),
        ("render", "AttributeError: foo", "manim_runtime"),
        ("render", "timed out", "sandbox_timeout"),
        ("layout_probe", "overlap", "layout_overlap"),
        ("duration_check", "overflow", "duration_overflow"),
        ("vlm_review", "score below threshold", "vlm_reject"),
        ("generate", "rate limit", "infra_or_llm"),
        ("render", "cancelled", "cancelled"),
        ("render", "DockerException: daemon unavailable", "infra_or_llm"),
        ("vlm_review", "ConnectionError: peer closed", "infra_or_llm"),
        ("other", "mystery", "unknown"),
    ],
)
def test_failure_taxonomy(stage: str, error: str, expected: str) -> None:
    assert classify_failure(stage, error) == expected


def test_gateway_step_collection_is_thread_isolated() -> None:
    gateway = ModelGateway()

    def work(tid: str):
        with gateway_call_context(task_id=tid, attempt=1, stage="generate") as calls:
            gateway.record(CallTelemetry("chat", "m", 2, 5, 3, 10, True))
            return calls

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(work, ["a", "b"])
    assert [first[0].task_id, second[0].task_id] == ["a", "b"]
    assert len(first) == len(second) == 1
    assert gateway.stats()["total_retries"] == 2


def test_offline_judge_regrades_inloop_and_caches(tmp_path: Path) -> None:
    video = tmp_path / "t1" / "Demo.mp4"
    video.parent.mkdir()
    video.write_bytes(b"video")
    result = TaskEvalResult(
        task_id="t1",
        difficulty="easy",
        category="geometry",
        status="succeeded",
        passed=True,
        passed_at_1=True,
        attempts=1,
        video_path=str(video),
        vlm_score=9,
        visual_status="passed",
        visual_passed=True,
        attribution=TrajectoryAttribution(),
    )
    summary = build_eval_summary("full", "m", [result])
    summary.run_id = "run"
    reviewer = MagicMock(model="independent", min_score=7, judge_protocol_hash="protocol")
    reviewer.review.return_value = VLMReviewResult(passed=False, score=5)
    graded = grade_summary_with_vlm(summary, {"t1": _task()}, reviewer, tmp_path)
    assert reviewer.review.call_count == 1
    assert graded.visual_pass_rate == 0
    assert graded.results[0].attribution is not None
    assert "inloop_pass_offline_fail" in graded.results[0].attribution.diagnostic_flags
    grade_summary_with_vlm(summary, {"t1": _task()}, reviewer, tmp_path)
    assert reviewer.review.call_count == 1
    assert json.loads((tmp_path / "judge.json").read_text())["results"][0]["vlm_score"] == 5


def test_comparison_requires_same_acceptance_contract() -> None:
    a = build_eval_summary(
        "full",
        "m",
        [
            TaskEvalResult(
                task_id="t",
                difficulty="easy",
                category="x",
                status="failed",
                passed=False,
                passed_at_1=False,
                attempts=1,
            )
        ],
    )
    b = build_eval_summary(
        "full",
        "m",
        [
            TaskEvalResult(
                task_id="t",
                difficulty="easy",
                category="x",
                status="succeeded",
                passed=True,
                passed_at_1=True,
                attempts=1,
            )
        ],
    )
    a.run_id, b.run_id = "a", "b"
    a.task_content_hashes = b.task_content_hashes = {"t": "same"}
    a.config_snapshot = {"enable_vlm_review": False}
    b.config_snapshot = {"enable_vlm_review": True}
    text = render_run_comparison_markdown(a, b)
    assert "Diagnostic only" in text and "## Fixed" not in text
    b.config_snapshot = dict(a.config_snapshot)
    assert "## Fixed (1)" in render_run_comparison_markdown(a, b)
    a.judge_model = b.judge_model = "independent"
    a.config_snapshot.update(judge_protocol_hash="protocol", judge_min_score=7)
    b.config_snapshot.update(judge_protocol_hash="protocol", judge_min_score=7)
    assert "Offline Visual Pass" in render_run_comparison_markdown(a, b)
    b.config_snapshot["judge_protocol_hash"] = "changed"
    fallback = render_run_comparison_markdown(a, b)
    assert "Pipeline Pass (in-loop)" in fallback and "## Fixed (1)" in fallback
    b.config_snapshot["enable_vlm_review"] = True
    assert "Diagnostic only" in render_run_comparison_markdown(a, b)


def test_resume_allows_operational_config_changes_but_rejects_contract_changes(
    tmp_path: Path,
) -> None:
    tasks = [_task()]
    initial = run_meta.make_run_meta(
        tasks=tasks,
        model="m",
        config={
            "enable_vlm_review": True,
            "max_retries": 3,
            "fresh_memory": True,
            "save_io": False,
            "gateway_chat_policy": {"max_retries": 3},
        },
        benchmark_name="bench.json",
        memory_db=None,
        run_id="r1",
    )
    run_meta.prepare_run_dir(tmp_path, initial, resume=False)

    resumed_ops = run_meta.make_run_meta(
        tasks=tasks,
        model="m",
        config={
            "enable_vlm_review": True,
            "max_retries": 3,
            "fresh_memory": False,
            "save_io": True,
            "gateway_chat_policy": {"max_retries": 5},
        },
        benchmark_name="bench.json",
        memory_db=None,
        run_id="r1",
    )
    run_meta.prepare_run_dir(tmp_path, resumed_ops, resume=True)

    resumed_contract = run_meta.make_run_meta(
        tasks=tasks,
        model="m",
        config={"enable_vlm_review": False, "max_retries": 3},
        benchmark_name="bench.json",
        memory_db=None,
        run_id="r1",
    )
    with pytest.raises(ValueError, match="config_snapshot changed"):
        run_meta.prepare_run_dir(tmp_path, resumed_contract, resume=True)


def test_offline_judge_keeps_benchmark_rubric_when_trajectory_rubric_empty(tmp_path: Path) -> None:
    task_dir = tmp_path / "t1"
    task_dir.mkdir()
    video = task_dir / "Demo.mp4"
    video.write_bytes(b"video")
    write_task_trajectory(
        task_dir,
        TaskTrajectory(
            task_id="t1",
            prompt="Draw a circle",
            eval_rubric="",
            model="m",
            status="succeeded",
            video_path=str(video),
        ),
    )
    summary = build_eval_summary(
        "full",
        "m",
        [
            TaskEvalResult(
                task_id="t1",
                difficulty="easy",
                category="geometry",
                status="succeeded",
                passed=True,
                passed_at_1=True,
                attempts=1,
                video_path=str(video),
            )
        ],
    )
    summary.run_id = "run"
    task_with_rubric = BenchmarkTask(
        id="t1",
        difficulty="easy",
        category="geometry",
        prompt="Draw a circle",
        pedagogical_intent="Show radius clearly",
    )
    reviewer = MagicMock(model="independent", min_score=7, judge_protocol_hash="protocol")
    reviewer.review.return_value = VLMReviewResult(passed=True, score=9)
    grade_summary_with_vlm(summary, {"t1": task_with_rubric}, reviewer, tmp_path)
    assert "Show radius clearly" in reviewer.review.call_args.kwargs["rubric"]


def test_report_grade_falls_back_to_vlm_api_base_and_zero_min_score(
    tmp_path: Path, monkeypatch
) -> None:
    from typer.testing import CliRunner

    import manim_harness.cli as cli_module
    from manim_harness.config import Settings

    run_dir = tmp_path / "run_1"
    task_dir = run_dir / "t1"
    task_dir.mkdir(parents=True)
    video = task_dir / "Demo.mp4"
    video.write_bytes(b"video")
    summary = build_eval_summary(
        "full",
        "m",
        [
            TaskEvalResult(
                task_id="t1",
                difficulty="easy",
                category="geometry",
                status="succeeded",
                passed=True,
                passed_at_1=True,
                attempts=1,
                video_path=str(video),
            )
        ],
    )
    summary.run_id = "run_1"
    (run_dir / "summary.json").write_text(summary.model_dump_json(), encoding="utf-8")

    fake_settings = Settings(
        vlm_model="openai/qwen-vl",
        vlm_api_key="vlm-key",
        vlm_api_base="https://vlm.example/v1",
        vlm_min_score=8,
        judge_model="",
        judge_api_key="",
        judge_api_base="",
        judge_min_score=7,
    )
    captured: dict[str, object] = {}

    class DummyReviewer:
        judge_protocol_hash = "proto"

        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)
            self.model = kwargs["model"]
            self.min_score = kwargs["min_score"]

        def review(self, **kwargs) -> VLMReviewResult:
            return VLMReviewResult(passed=True, score=8)

    monkeypatch.setattr(cli_module, "load_settings", lambda: fake_settings)
    monkeypatch.setattr(cli_module, "VLMVisualReviewer", DummyReviewer)

    res = CliRunner().invoke(cli_module.app, ["report", str(run_dir), "--grade", "--judge-min-score", "0"])
    assert res.exit_code == 0, res.output
    assert captured["api_base"] == "https://vlm.example/v1"
    assert captured["min_score"] == 0
    assert captured["gateway"] is not None


def test_failure_category_includes_token_budget_exceeded() -> None:
    from manim_harness.eval.attribution import FailureCategory

    assert FailureCategory.TOKEN_BUDGET_EXCEEDED == "token_budget_exceeded"
    assert "token_budget_exceeded" in set(FailureCategory)
