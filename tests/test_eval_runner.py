"""Unit tests for the stratified benchmark loader and batch evaluator."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from unittest.mock import MagicMock

from manim_harness.eval.runner import (
    BenchmarkTask,
    EvalSummary,
    TaskEvalResult,
    grade_summary_with_vlm,
    load_benchmark,
    load_eval_summaries,
    render_ablation_markdown,
    render_comparison_markdown,
    run_benchmark,
)
from manim_harness.sandbox.docker_runner import DockerSandboxRunner, SandboxConfig
from manim_harness.verify.vlm_reviewer import VLMReviewResult


def test_load_benchmark_mini_and_filters() -> None:
    bench_path = Path(__file__).resolve().parent.parent / "benchmarks" / "manim_bench_mini.json"
    tasks = load_benchmark(bench_path)
    assert len(tasks) == 15

    counts = {"easy": 0, "medium": 0, "hard": 0}
    for task in tasks:
        counts[task.difficulty] += 1
    assert counts == {"easy": 5, "medium": 5, "hard": 5}

    hard_only = load_benchmark(bench_path, difficulties=["hard"], limit=3)
    assert len(hard_only) == 3
    assert all(t.difficulty == "hard" for t in hard_only)


def test_load_manim_bench_v1_dataset() -> None:
    bench_path = Path(__file__).resolve().parent.parent / "benchmarks" / "manim_bench_v1.json"
    tasks = load_benchmark(bench_path)
    assert len(tasks) == 100
    assert len({t.id for t in tasks}) == 100

    counts: dict[str, int] = {}
    for t in tasks:
        counts[t.difficulty] = counts.get(t.difficulty, 0) + 1
        assert t.prompt and t.reference_code and t.scene_name and t.category
        assert t.source == "SuienR/ManimBench-v1"
        ast.parse(t.reference_code)
    assert counts == {"easy": 60, "medium": 35, "hard": 5}

    sliced = load_benchmark(bench_path, offset=10, limit=5)
    assert [t.id for t in sliced] == [t.id for t in tasks[10:15]]

    cat = tasks[0].category
    by_cat = load_benchmark(bench_path, categories=[cat.upper()])
    assert by_cat and all(t.category == cat for t in by_cat)

    picked = load_benchmark(bench_path, task_ids=[tasks[3].id, tasks[7].id])
    assert [t.id for t in picked] == [tasks[3].id, tasks[7].id]


def test_load_manibench_pilot_dataset() -> None:
    root = Path(__file__).resolve().parent.parent / "benchmarks"
    tasks = load_benchmark(root / "manibench_pilot.json")
    assert len(tasks) == 12
    assert len({t.id for t in tasks}) == 12
    counts: dict[str, int] = {}
    for t in tasks:
        counts[t.difficulty] = counts.get(t.difficulty, 0) + 1
        assert t.source == "nabin2004/ManiBench"
        assert t.prompt and t.required_visual_events and t.coverage_requirements
        assert "Required visual events:" in t.format_vlm_rubric()
    assert counts == {"easy": 2, "medium": 5, "hard": 5}

    mini = load_benchmark(root / "manim_bench_mini.json")
    assert all(t.format_vlm_rubric() == "" for t in mini)


def test_run_benchmark_resume_and_incremental_checkpoint(tmp_path: Path) -> None:
    tasks = [
        BenchmarkTask(id=f"t{i}", difficulty="easy", category="a", prompt=f"p{i}")
        for i in range(1, 4)
    ]
    calls: list[str] = []
    failed_once = False

    def fake_pipeline(**kwargs):
        nonlocal failed_once
        calls.append(kwargs["prompt"])
        if kwargs["prompt"] == "p2" and not failed_once:
            failed_once = True
            raise RuntimeError("temporary error")
        return {"status": "succeeded", "attempt": 1, "video_path": None, "history": []}

    runner = DockerSandboxRunner(SandboxConfig())
    first = run_benchmark(
        tasks, tmp_path, runner, model="m", run_id="run1", pipeline_fn=fake_pipeline
    )
    assert first.total_tasks == 3
    assert first.results[1].status == "error"
    assert len(json.loads((tmp_path / "run1" / "summary.json").read_text())["results"]) == 3
    calls.clear()
    resumed = run_benchmark(
        tasks, tmp_path, runner, model="m", run_id="run1", pipeline_fn=fake_pipeline, resume=True
    )
    assert calls == ["p2"]
    assert resumed.passed_count == 3
    assert (tmp_path / "run1" / "run_meta.json").is_file()


def test_run_benchmark_aggregates_metrics_and_writes_reports(tmp_path: Path) -> None:
    tasks = [
        BenchmarkTask(id="t1", difficulty="easy", category="math", prompt="p1"),
        BenchmarkTask(id="t2", difficulty="medium", category="algo", prompt="p2"),
        BenchmarkTask(id="t3", difficulty="hard", category="ml", prompt="p3"),
    ]

    states = {
        "p1": {
            "status": "succeeded",
            "attempt": 1,
            "precheck_catches": 0,
            "precheck_ms_total": 4.2,
            "total_prompt_tokens": 100,
            "total_completion_tokens": 200,
            "video_path": str(tmp_path / "t1.mp4"),
            "last_error": "",
            "history": [{"attempt": 1, "stage": "render", "duration_seconds": 2.0}],
        },
        "p2": {
            "status": "succeeded",
            "attempt": 2,
            "precheck_catches": 1,
            "precheck_ms_total": 8.0,
            "total_prompt_tokens": 250,
            "total_completion_tokens": 350,
            "video_path": str(tmp_path / "t2.mp4"),
            "last_error": "",
            "history": [
                {"attempt": 1, "stage": "precheck", "duration_seconds": 0.008},
                {"attempt": 2, "stage": "render", "duration_seconds": 3.0},
            ],
        },
        "p3": {
            "status": "failed_max_retries",
            "attempt": 3,
            "precheck_catches": 1,
            "precheck_ms_total": 9.5,
            "total_prompt_tokens": 400,
            "total_completion_tokens": 500,
            "video_path": None,
            "last_error": "SyntaxError",
            "history": [
                {"attempt": 1, "stage": "precheck", "duration_seconds": 0.005},
                {"attempt": 2, "stage": "render", "duration_seconds": 1.0},
                {"attempt": 3, "stage": "render", "duration_seconds": 1.0},
            ],
        },
    }

    def fake_pipeline(**kwargs):
        return states[kwargs["prompt"]]

    summary = run_benchmark(
        tasks=tasks,
        output_dir=tmp_path,
        runner=DockerSandboxRunner(SandboxConfig()),
        llm_client=MagicMock(),
        model="deepseek/deepseek-chat",
        enable_precheck=True,
        run_id="run1",
        pipeline_fn=fake_pipeline,
    )

    assert summary.total_tasks == 3
    assert summary.passed_count == 2
    assert summary.pass_at_1_count == 1
    assert summary.pass_at_1_rate == 0.3333
    assert summary.pass_overall_rate == 0.6667
    assert summary.zero_overlap_rate is None
    assert summary.avg_attempts == 2.0
    assert summary.total_precheck_catches == 2
    assert summary.avg_render_seconds == 2.333
    assert summary.total_prompt_tokens == 750
    assert summary.total_completion_tokens == 1050

    summary_json = tmp_path / "run1" / "summary.json"
    report_md = tmp_path / "run1" / "report.md"
    assert summary_json.exists()
    assert report_md.exists()
    loaded = json.loads(summary_json.read_text(encoding="utf-8"))
    assert loaded["total_precheck_catches"] == 2
    assert "Pipeline Overall Pass" in report_md.read_text(encoding="utf-8")


def test_render_comparison_markdown() -> None:
    v0 = EvalSummary(
        variant="v0",
        model="deepseek/deepseek-chat",
        total_tasks=10,
        passed_count=7,
        pass_at_1_count=4,
        pass_at_1_rate=0.4,
        pass_overall_rate=0.7,
        avg_attempts=2.1,
        total_precheck_catches=0,
        avg_precheck_ms=0.0,
        avg_render_seconds=6.5,
        total_prompt_tokens=3000,
        total_completion_tokens=6000,
    )
    v1 = EvalSummary(
        variant="v1",
        model="deepseek/deepseek-chat",
        total_tasks=10,
        passed_count=9,
        pass_at_1_count=5,
        pass_at_1_rate=0.5,
        pass_overall_rate=0.9,
        avg_attempts=1.6,
        total_precheck_catches=4,
        avg_precheck_ms=5.2,
        avg_render_seconds=4.1,
        total_prompt_tokens=2200,
        total_completion_tokens=4500,
    )
    md = render_comparison_markdown(v0, v1)
    assert "V0 vs V1 Evaluation Comparison" in md
    assert "+20.0pp" in md
    assert "+4" in md
    assert "-2300" in md


def test_run_benchmark_isolates_task_exception(tmp_path: Path) -> None:
    tasks = [
        BenchmarkTask(id="t1", difficulty="medium", category="math", prompt="p1"),
        BenchmarkTask(id="t2", difficulty="medium", category="algo", prompt="p2"),
    ]

    def fake_pipeline(**kwargs):
        if kwargs["prompt"] == "p1":
            raise RuntimeError("peer closed connection")
        return {
            "status": "succeeded",
            "attempt": 1,
            "precheck_catches": 0,
            "precheck_ms_total": 1.0,
            "layout_probe_catches": 0,
            "layout_passed": True,
            "vlm_rejections": 0,
            "last_vlm_score": 9,
            "memory_pos_hits": 0,
            "memory_neg_hits": 0,
            "memory_saved_pos": 1,
            "memory_saved_neg": 0,
            "total_prompt_tokens": 100,
            "total_completion_tokens": 200,
            "video_path": str(tmp_path / "t2.mp4"),
            "last_error": "",
            "history": [{"attempt": 1, "stage": "render", "duration_seconds": 1.5}],
        }

    summary = run_benchmark(
        tasks=tasks,
        output_dir=tmp_path,
        runner=DockerSandboxRunner(SandboxConfig()),
        llm_client=MagicMock(),
        run_id="run1",
        model="deepseek/deepseek-flash",
        pipeline_fn=fake_pipeline,
    )

    assert summary.total_tasks == 2
    assert summary.passed_count == 1
    assert summary.pass_at_1_count == 1
    assert summary.results[0].task_id == "t1"
    assert summary.results[0].status == "error"
    assert summary.results[0].passed is False
    assert "RuntimeError: peer closed connection" in summary.results[0].last_error
    assert summary.results[1].task_id == "t2"
    assert summary.results[1].status == "succeeded"
    assert (tmp_path / "run1" / "summary.json").exists()
    assert (tmp_path / "run1" / "report.md").exists()


def test_render_ablation_markdown_and_load_summaries(tmp_path: Path) -> None:
    sample_tasks = [
        ("e01_circle", "easy", "geometry"),
        ("m01_grad", "medium", "ml"),
        ("h01_attn", "hard", "ml"),
    ]
    specs = {
        "v0": [True, True, False],
        "v1": [True, True, False],
        "v2": [True, True, True],
        "v3": [True, True, True],
    }

    for variant, pass_flags in specs.items():
        results: list[TaskEvalResult] = []
        for idx, ((tid, diff, cat), passed) in enumerate(zip(sample_tasks, pass_flags)):
            attempts = 1 if (variant == "v3" or idx == 0) else (2 if passed else 3)
            vlm_score = (9 if variant == "v3" else 8) if variant in {"v2", "v3"} else None
            results.append(
                TaskEvalResult(
                    task_id=tid,
                    difficulty=diff,
                    category=cat,
                    status="succeeded" if passed else "failed_max_retries",
                    passed=passed,
                    passed_at_1=passed and attempts == 1,
                    attempts=attempts,
                    precheck_catches=1 if variant in {"v1", "v2", "v3"} and idx == 2 else 0,
                    layout_probe_catches=1 if variant == "v2" and idx == 2 else 0,
                    zero_overlap=(passed if variant in {"v2", "v3"} else None),
                    vlm_rejections=0
                    if variant == "v3"
                    else (1 if variant == "v2" and idx == 2 else 0),
                    vlm_score=vlm_score,
                    memory_hits=2 if variant == "v3" else 0,
                    memory_saved=1 if variant == "v3" else 0,
                    render_seconds=2.5,
                    prompt_tokens=100 * attempts,
                    completion_tokens=400 * attempts,
                )
            )

        passed_cnt = sum(1 for r in results if r.passed)
        p1_cnt = sum(1 for r in results if r.passed_at_1)
        summary = EvalSummary(
            variant=variant,
            model="deepseek/deepseek-flash",
            total_tasks=len(results),
            passed_count=passed_cnt,
            pass_at_1_count=p1_cnt,
            pass_at_1_rate=round(p1_cnt / len(results), 4),
            pass_overall_rate=round(passed_cnt / len(results), 4),
            avg_attempts=round(sum(r.attempts for r in results) / len(results), 3),
            total_precheck_catches=sum(r.precheck_catches for r in results),
            avg_precheck_ms=5.0,
            total_layout_probe_catches=sum(r.layout_probe_catches for r in results),
            zero_overlap_rate=(
                round(passed_cnt / len(results), 4) if variant in {"v2", "v3"} else None
            ),
            total_vlm_rejections=sum(r.vlm_rejections for r in results),
            avg_vlm_score=(
                round(
                    sum(r.vlm_score for r in results if r.vlm_score is not None) / len(results), 2
                )
                if variant in {"v2", "v3"}
                else None
            ),
            total_memory_hits=sum(r.memory_hits for r in results),
            total_memory_saved=sum(r.memory_saved for r in results),
            avg_render_seconds=2.5,
            total_prompt_tokens=sum(r.prompt_tokens for r in results),
            total_completion_tokens=sum(r.completion_tokens for r in results),
            results=results,
        )
        v_dir = tmp_path / variant
        v_dir.mkdir(parents=True, exist_ok=True)
        (v_dir / "summary.json").write_text(summary.model_dump_json(indent=2), encoding="utf-8")

    loaded = load_eval_summaries(tmp_path)
    assert [s.variant for s in loaded] == ["v0", "v1", "v2", "v3"]

    md = render_ablation_markdown(loaded)
    assert "# Manim Harness Multi-Variant Ablation Report" in md
    assert "## Unified Comparison (Denominator = N)" in md
    assert "## Internal Harness Diagnostics" in md
    assert "| Metric | V0 | V1 | V2 | V3 | V3 vs V0 |" in md
    assert "## Breakdown by Difficulty" in md
    assert "| easy |" in md
    assert "| medium |" in md
    assert "| hard |" in md
    assert "## Per-Task Matrix" in md
    assert "h01_attn" in md
    assert "PASS (1, VLM 9)" in md
    assert "FAIL (3)" in md


def test_grade_summary_with_vlm_backfills_baseline_scores(tmp_path: Path) -> None:
    v0_t1 = tmp_path / "v0" / "t1"
    v0_t2 = tmp_path / "v0" / "t2"
    v0_t1.mkdir(parents=True)
    v0_t2.mkdir(parents=True)
    mp4_1 = v0_t1 / "GeneratedScene.mp4"
    mp4_2 = v0_t2 / "GeneratedScene.mp4"
    mp4_1.write_bytes(b"mp4-1")
    mp4_2.write_bytes(b"mp4-2")

    v0_summary = EvalSummary(
        variant="v0",
        model="deepseek/deepseek-flash",
        total_tasks=2,
        passed_count=2,
        pass_at_1_count=2,
        pass_at_1_rate=1.0,
        pass_overall_rate=1.0,
        avg_attempts=1.0,
        total_precheck_catches=0,
        avg_precheck_ms=0.0,
        avg_render_seconds=2.0,
        total_prompt_tokens=100,
        total_completion_tokens=200,
        results=[
            TaskEvalResult(
                task_id="t1",
                difficulty="hard",
                category="ml",
                status="succeeded",
                passed=True,
                passed_at_1=True,
                attempts=1,
                video_path=str(mp4_1),
            ),
            TaskEvalResult(
                task_id="t2",
                difficulty="hard",
                category="math",
                status="succeeded",
                passed=True,
                passed_at_1=True,
                attempts=1,
                video_path=str(mp4_2),
            ),
        ],
    )
    (tmp_path / "v0" / "summary.json").write_text(
        v0_summary.model_dump_json(indent=2), encoding="utf-8"
    )

    v2_dir = tmp_path / "v2"
    v2_dir.mkdir(parents=True)
    v2_summary = EvalSummary(
        variant="v2",
        model="deepseek/deepseek-flash",
        total_tasks=2,
        passed_count=2,
        pass_at_1_count=1,
        pass_at_1_rate=0.5,
        pass_overall_rate=1.0,
        avg_attempts=1.5,
        total_precheck_catches=0,
        avg_precheck_ms=5.0,
        avg_vlm_score=8.5,
        avg_render_seconds=4.0,
        total_prompt_tokens=300,
        total_completion_tokens=600,
        results=[
            TaskEvalResult(
                task_id="t1",
                difficulty="hard",
                category="ml",
                status="succeeded",
                passed=True,
                passed_at_1=True,
                attempts=1,
                vlm_score=8,
            ),
            TaskEvalResult(
                task_id="t2",
                difficulty="hard",
                category="math",
                status="succeeded",
                passed=True,
                passed_at_1=False,
                attempts=2,
                vlm_score=9,
            ),
        ],
    )
    (v2_dir / "summary.json").write_text(v2_summary.model_dump_json(indent=2), encoding="utf-8")

    tasks_by_id = {
        "t1": BenchmarkTask(id="t1", difficulty="hard", category="ml", prompt="Prompt 1"),
        "t2": BenchmarkTask(id="t2", difficulty="hard", category="math", prompt="Prompt 2"),
    }

    reviewed_prompts: list[str] = []

    def fake_review(prompt: str, video_path: Path, output_dir: Path) -> VLMReviewResult:
        reviewed_prompts.append(prompt)
        if prompt == "Prompt 1":
            return VLMReviewResult(passed=True, score=8)
        return VLMReviewResult(passed=False, score=5, issues=["Overlapping label"])

    mock_vlm = MagicMock()
    mock_vlm.review.side_effect = fake_review

    graded_v0 = grade_summary_with_vlm(v0_summary, tasks_by_id, mock_vlm, tmp_path)
    graded_v2 = grade_summary_with_vlm(v2_summary, tasks_by_id, mock_vlm, tmp_path)

    assert reviewed_prompts == ["Prompt 1", "Prompt 2"]
    assert graded_v0.render_pass_rate == 1.0
    assert graded_v0.visual_pass_rate == 0.5
    assert graded_v0.avg_vlm_score == 6.5
    assert graded_v2.visual_pass_rate == 1.0

    # judge.json is written separately and raw summary.json is preserved untouched
    assert (tmp_path / "v0" / "judge.json").is_file()
    raw_v0 = EvalSummary.model_validate_json(
        (tmp_path / "v0" / "summary.json").read_text(encoding="utf-8")
    )
    assert raw_v0.visual_pass_rate is None
    assert raw_v0.results[0].vlm_score is None

    reloaded_v0 = load_eval_summaries(tmp_path, variants=["v0"])[0]
    assert reloaded_v0.visual_pass_rate == 0.5
    assert reloaded_v0.avg_vlm_score == 6.5

    ablation_md = render_ablation_markdown([graded_v0, graded_v2])
    assert "| Render Pass |" in ablation_md
    assert "| Visual Pass |" in ablation_md
    assert "Visual Pass 95% CI" in ablation_md
    assert "RENDER_ONLY (VLM 5)" in ablation_md
    assert "VIS_PASS (VLM 8)" in ablation_md


def test_wilson_ci_and_force_regrade_under_external_judge(tmp_path: Path) -> None:
    from manim_harness.eval.runner import wilson_ci

    assert wilson_ci(0, 0) == (0.0, 0.0)
    lo, hi = wilson_ci(48, 60)
    assert 0.67 < lo < 0.80 < hi < 0.90

    v2_dir = tmp_path / "v2" / "t1"
    v2_dir.mkdir(parents=True)
    mp4 = v2_dir / "GeneratedScene.mp4"
    mp4.write_bytes(b"mp4-v2")

    v2_summary = EvalSummary(
        variant="v2",
        model="deepseek/deepseek-flash",
        benchmark_name="manim_bench_v1.json",
        memory_frozen=True,
        memory_entries_at_start=40,
        total_tasks=1,
        passed_count=1,
        pass_at_1_count=1,
        pass_at_1_rate=1.0,
        pass_overall_rate=1.0,
        avg_attempts=1.0,
        total_precheck_catches=0,
        avg_precheck_ms=0.0,
        avg_render_seconds=2.0,
        total_prompt_tokens=100,
        total_completion_tokens=200,
        results=[
            TaskEvalResult(
                task_id="t1",
                difficulty="hard",
                category="ml",
                status="succeeded",
                passed=True,
                passed_at_1=True,
                attempts=1,
                vlm_score=9,
                visual_passed=True,
                video_path=str(mp4),
            )
        ],
    )
    tasks_by_id = {"t1": BenchmarkTask(id="t1", difficulty="hard", category="ml", prompt="P1")}

    mock_judge = MagicMock()
    mock_judge.model = "gemini/gemini-2.5-flash"
    mock_judge.review.return_value = VLMReviewResult(
        passed=False, score=6, issues=["Missing arrow"]
    )

    # force=False preserves existing v2 score; force=True re-grades under external judge
    kept = grade_summary_with_vlm(
        v2_summary.model_copy(deep=True), tasks_by_id, mock_judge, tmp_path, force=False
    )
    assert kept.results[0].vlm_score == 9
    assert mock_judge.review.call_count == 0

    regraded = grade_summary_with_vlm(v2_summary, tasks_by_id, mock_judge, tmp_path, force=True)
    assert mock_judge.review.call_count == 1
    assert regraded.judge_model == "gemini/gemini-2.5-flash"
    assert regraded.results[0].vlm_score == 6
    assert regraded.results[0].visual_passed is False
    assert regraded.visual_pass_rate == 0.0

    md = render_ablation_markdown([regraded])
    assert "**Benchmark**: `manim_bench_v1.json`" in md
    assert "**Visual Judge**: `gemini/gemini-2.5-flash`" in md
    assert "frozen=True, entries_at_start=40" in md
    assert "Visual Pass 95% CI" in md


def test_effective_avg_visual_score_locks_denominator_to_all_tasks() -> None:
    from manim_harness.eval.runner import effective_avg_visual_score

    summary = EvalSummary(
        variant="v3",
        model="deepseek/deepseek-flash",
        total_tasks=4,
        passed_count=2,
        pass_at_1_count=0,
        pass_at_1_rate=0.0,
        pass_overall_rate=0.5,
        avg_attempts=2.0,
        total_precheck_catches=0,
        avg_precheck_ms=0.0,
        avg_vlm_score=8.0,  # stale survivor-biased average (16 / 2)
        avg_render_seconds=2.0,
        total_prompt_tokens=100,
        total_completion_tokens=200,
        results=[
            TaskEvalResult(
                task_id="t1",
                difficulty="easy",
                category="m",
                status="succeeded",
                passed=True,
                passed_at_1=False,
                attempts=2,
                vlm_score=8,
                visual_passed=True,
            ),
            TaskEvalResult(
                task_id="t2",
                difficulty="easy",
                category="m",
                status="succeeded",
                passed=True,
                passed_at_1=False,
                attempts=2,
                vlm_score=8,
                visual_passed=True,
            ),
            TaskEvalResult(
                task_id="t3",
                difficulty="hard",
                category="m",
                status="failed_max_retries",
                passed=False,
                passed_at_1=False,
                attempts=3,
                vlm_score=None,
            ),
            TaskEvalResult(
                task_id="t4",
                difficulty="hard",
                category="m",
                status="error",
                passed=False,
                passed_at_1=False,
                attempts=0,
                vlm_score=None,
            ),
        ],
    )
    # (8 + 8 + 0 + 0) / 4 = 4.00, not 8.00
    assert effective_avg_visual_score(summary) == 4.0
    md = render_ablation_markdown([summary])
    assert "| Avg Visual Score | 4.00 |" in md
