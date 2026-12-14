"""CLI entrypoint for manim-harness."""

# Typer declares command parameters through Option/Argument default values.
# ruff: noqa: B008

from __future__ import annotations

import subprocess
import uuid
from hashlib import sha256
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from manim_harness.agent.graph import LiteLLMClient, run_pipeline
from manim_harness.config import load_settings
from manim_harness.eval.judge import load_run_summary
from manim_harness.eval.reporting import render_run_comparison_markdown, render_run_markdown
from manim_harness.eval.runner import (
    EvalSummary,
    grade_summary_with_vlm,
    load_benchmark,
    load_eval_summaries,
    render_ablation_markdown,
    run_benchmark,
)
from manim_harness.memory.episodic_memory import DualChannelMemoryBank, LiteLLMEmbedder
from manim_harness.sandbox.docker_runner import DockerSandboxRunner, SandboxConfig
from manim_harness.verify.vlm_reviewer import VLMVisualReviewer

app = typer.Typer(
    name="manim-harness",
    help="Self-healing Manim animation generation agent harness.",
    no_args_is_help=True,
)
memory_app = typer.Typer(
    name="memory",
    help="Inspect or manage the M+/M- dual-channel episodic memory bank.",
    no_args_is_help=True,
)
app.add_typer(memory_app, name="memory")
console = Console()


def _make_runner(
    image: str | None = None,
    timeout: int | None = None,
    quality: str | None = None,
) -> tuple[DockerSandboxRunner, str]:
    settings = load_settings()
    config = SandboxConfig(
        image=image or settings.sandbox_image,
        timeout_seconds=timeout or settings.sandbox_timeout,
        memory_limit=settings.sandbox_memory_limit,
        cpus=settings.sandbox_cpus,
        pids_limit=settings.sandbox_pids_limit,
        quality=quality or settings.sandbox_quality,
    )
    return DockerSandboxRunner(config=config), settings.llm_model


def _make_vlm_reviewer(gateway=None) -> VLMVisualReviewer:
    settings = load_settings()
    return VLMVisualReviewer(
        model=settings.vlm_model,
        api_key=settings.vlm_api_key,
        api_base=settings.vlm_api_base,
        min_score=settings.vlm_min_score,
        sandbox_image=settings.sandbox_image,
        gateway=gateway,
    )


def _make_memory_bank(db_path: Path | None = None, gateway=None) -> DualChannelMemoryBank:
    settings = load_settings()
    emb_model, emb_key, emb_base = settings.resolve_embedding_config()
    embedder = (
        LiteLLMEmbedder(
            model=emb_model,
            api_key=emb_key,
            api_base=emb_base or None,
            gateway=gateway,
        )
        if emb_key
        else None
    )
    return DualChannelMemoryBank(
        db_path=db_path or Path(settings.memory_db_path),
        embedder=embedder,
    )


def _require_docker_ready(runner: DockerSandboxRunner) -> None:
    docker_ok, detail = runner.is_docker_available()
    if not docker_ok:
        console.print(f"[red]Docker daemon is not running:[/red] {detail}")
        raise typer.Exit(code=1)
    if not runner.image_exists():
        console.print(
            f"[red]Sandbox image '{runner.config.image}' not found.[/red] "
            "Run `uv run manim-harness build-sandbox` first."
        )
        raise typer.Exit(code=1)


@memory_app.command("stats")
def memory_stats(
    db: Path | None = typer.Option(None, help="Path to episodic memory SQLite DB."),
) -> None:
    """Show M+ / M- counts and hit statistics."""
    load_dotenv()
    bank = _make_memory_bank(db)
    st = bank.stats()

    table = Table(title="Episodic Memory Bank Stats")
    table.add_column("Field", style="bold")
    table.add_column("Value")
    table.add_row("DB Path", str(st["db_path"]))
    table.add_row("M+ (Positive Patterns)", str(st["positive_count"]))
    table.add_row("M- (Failure Pitfalls)", str(st["negative_count"]))
    table.add_row("Total Entries", str(st["total_count"]))
    table.add_row("Total Retrieval Hits", str(st["total_hits"]))
    console.print(table)


@memory_app.command("list")
def memory_list(
    channel: str | None = typer.Option(None, help="Filter by channel: positive or negative."),
    limit: int = typer.Option(10, help="Maximum entries to show."),
    db: Path | None = typer.Option(None, help="Path to episodic memory SQLite DB."),
) -> None:
    """List stored M+ / M- entries ordered by hits and recency."""
    load_dotenv()
    normalized = channel.strip().lower() if channel else None
    if normalized not in {None, "positive", "negative"}:
        console.print("[red]Invalid --channel.[/red] Choose `positive` or `negative`.")
        raise typer.Exit(code=1)

    bank = _make_memory_bank(db)
    entries = bank.list_entries(channel=normalized, limit=limit)  # type: ignore[arg-type]
    if not entries:
        console.print("[dim]Episodic memory bank is currently empty.[/dim]")
        return

    table = Table(title="Episodic Memory Entries")
    table.add_column("ID", style="bold")
    table.add_column("Channel")
    table.add_column("Hits")
    table.add_column("Score")
    table.add_column("Type / Topic")
    table.add_column("Rule / Pattern")

    for e in entries:
        ch_label = "[green]M+[/green]" if e.channel == "positive" else "[red]M-[/red]"
        topic_col = f"[{e.error_type}] {e.topic[:28]}" if e.error_type else e.topic[:34]
        rule_col = e.rule_or_pattern[:80] + ("..." if len(e.rule_or_pattern) > 80 else "")
        table.add_row(str(e.id), ch_label, str(e.hits), str(e.score), topic_col, rule_col)
    console.print(table)


@memory_app.command("clear")
def memory_clear(
    db: Path | None = typer.Option(None, help="Path to episodic memory SQLite DB."),
) -> None:
    """Clear all entries from the episodic memory bank."""
    load_dotenv()
    bank = _make_memory_bank(db)
    bank.clear()
    console.print(f"[green]Cleared episodic memory bank:[/green] {bank.db_path}")


@app.command()
def check() -> None:
    """Check Docker daemon, sandbox image, LLM/VLM keys, and memory bank readiness."""
    load_dotenv()
    settings = load_settings()
    runner, _ = _make_runner()

    docker_ok, docker_detail = runner.is_docker_available()
    image_ok = runner.image_exists() if docker_ok else False
    key_ok = settings.has_any_api_key()
    vlm_ok = settings.has_vlm_config()
    mem_stats = _make_memory_bank().stats()

    table = Table(title="Manim Harness Readiness Check")
    table.add_column("Check", style="bold")
    table.add_column("Status")
    table.add_column("Detail")

    table.add_row(
        "Docker Daemon",
        "[green]OK[/green]" if docker_ok else "[red]NOT READY[/red]",
        docker_detail,
    )
    table.add_row(
        "Sandbox Image",
        "[green]OK[/green]" if image_ok else "[yellow]MISSING[/yellow]",
        settings.sandbox_image
        if image_ok
        else f"{settings.sandbox_image} (run `manim-harness build-sandbox`)",
    )
    table.add_row(
        "LLM API Key",
        "[green]OK[/green]" if key_ok else "[yellow]MISSING[/yellow]",
        f"model={settings.llm_model}"
        if key_ok
        else "Set DEEPSEEK_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY in .env",
    )
    table.add_row(
        "VLM Reviewer",
        "[green]OK[/green]" if vlm_ok else "[yellow]OPTIONAL[/yellow]",
        f"model={settings.vlm_model} base={settings.vlm_api_base}"
        if vlm_ok
        else "Set VLM_API_KEY in .env to enable visual review (skips gracefully if unset)",
    )
    table.add_row(
        "Memory Bank",
        "[green]OK[/green]",
        f"{mem_stats['db_path']} (M+={mem_stats['positive_count']}, M-={mem_stats['negative_count']}, hits={mem_stats['total_hits']})",
    )

    console.print(table)


@app.command("build-sandbox")
def build_sandbox(
    dockerfile: Path = typer.Option(Path("docker/Dockerfile"), help="Path to sandbox Dockerfile."),
    tag: str | None = typer.Option(None, help="Docker image tag (defaults to SANDBOX_IMAGE)."),
) -> None:
    """Build the isolated Manim Docker sandbox image."""
    load_dotenv()
    settings = load_settings()
    target_tag = tag or settings.sandbox_image
    runner, _ = _make_runner(image=target_tag)

    docker_ok, detail = runner.is_docker_available()
    if not docker_ok:
        console.print(f"[red]Docker daemon is not running:[/red] {detail}")
        raise typer.Exit(code=1)

    if not dockerfile.exists():
        console.print(f"[red]Dockerfile not found:[/red] {dockerfile}")
        raise typer.Exit(code=1)

    cmd = ["docker", "build", "-t", target_tag, "-f", str(dockerfile), str(dockerfile.parent)]
    console.print(f"[bold]Building sandbox image:[/bold] {' '.join(cmd)}")
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        console.print("[red]Docker build failed.[/red]")
        raise typer.Exit(code=proc.returncode)
    console.print(f"[green]Built sandbox image:[/green] {target_tag}")


@app.command()
def run(
    prompt: str = typer.Argument(..., help="Natural language description of the animation."),
    model: str | None = typer.Option(None, help="LiteLLM model identifier."),
    max_retries: int | None = typer.Option(None, help="Maximum render/fix attempts."),
    out: Path = typer.Option(Path("outputs"), help="Base directory for generated artifacts."),
    timeout: int | None = typer.Option(None, help="Sandbox render timeout in seconds."),
    quality: str | None = typer.Option(None, help="Manim quality flag (ql/qm/qh)."),
    precheck: bool = typer.Option(
        True,
        "--precheck/--no-precheck",
        help="Enable 10ms AST static precheck before Docker rendering.",
    ),
    layout_probe: bool = typer.Option(
        True,
        "--layout-probe/--no-layout-probe",
        help="Enable deterministic geometry bounding-box probe on rest frames.",
    ),
    vlm: bool = typer.Option(
        True,
        "--vlm/--no-vlm",
        help="Enable VLM visual review after layout probe passes (skips if VLM_API_KEY unset).",
    ),
    memory: bool = typer.Option(
        True,
        "--memory/--no-memory",
        help="Enable dual-channel M+/M- episodic memory retrieval and distillation (V3).",
    ),
    memory_judge: bool | None = typer.Option(
        None,
        "--memory-judge/--no-memory-judge",
        help="Filter retrieved memories with a batch LLM judge.",
    ),
    save_io: bool = typer.Option(False, "--save-io"),
    narration: bool = typer.Option(
        False,
        "--narration/--no-narration",
        help="Generate free Edge TTS voiceover, constrain Manim timing to speech durations, and mux audio.",
    ),
    voice: str | None = typer.Option(
        None,
        help="Edge TTS voice name (defaults to auto-detect ZH/EN, e.g. zh-CN-XiaoxiaoNeural).",
    ),
    resume_dir: Path | None = typer.Option(
        None,
        "--resume-dir",
        help="Resume an interrupted single-scene run from its saved SQLite checkpoint.",
    ),
) -> None:
    """Run the LangGraph self-healing pipeline for a single prompt."""
    load_dotenv()
    settings = load_settings()
    runner, default_model = _make_runner(timeout=timeout, quality=quality)
    _require_docker_ready(runner)
    gateway = settings.build_model_gateway()
    vlm_reviewer = _make_vlm_reviewer(gateway=gateway)
    memory_bank = _make_memory_bank(gateway=gateway) if memory else None

    judge = settings.build_memory_judge(gateway, enabled=memory_judge) if memory else None
    chosen_model = model or default_model
    retries = max_retries or settings.max_retries
    resume_flag = resume_dir is not None
    if resume_dir is not None:
        if not resume_dir.is_dir():
            raise typer.BadParameter(f"Resume directory does not exist: {resume_dir}")
        run_dir = resume_dir
    else:
        run_dir = out / f"run_{uuid.uuid4().hex[:8]}"

    console.print(
        f"[bold]{'Resuming' if resume_flag else 'Running'} full pipeline[/bold] "
        f"model={chosen_model} max_retries={retries}"
    )
    console.print(f"[dim]Output directory:[/dim] {run_dir}")

    final_state = run_pipeline(
        prompt=prompt,
        output_dir=run_dir,
        runner=runner,
        llm_client=LiteLLMClient(gateway=gateway),
        vlm_reviewer=vlm_reviewer,
        memory_bank=memory_bank,
        model=chosen_model,
        max_retries=retries,
        enable_precheck=precheck,
        enable_layout_probe=layout_probe,
        enable_vlm_review=vlm,
        enable_memory=memory,
        memory_top_k_pos=settings.memory_top_k_pos,
        memory_top_k_neg=settings.memory_top_k_neg,
        memory_min_relevance=settings.memory_min_relevance,
        memory_judge=judge,
        memory_coarse_top_k_pos=settings.memory_coarse_top_k_pos,
        memory_coarse_top_k_neg=settings.memory_coarse_top_k_neg,
        memory_coarse_min_relevance=settings.memory_coarse_min_relevance,
        save_io=save_io,
        enable_narration=narration,
        tts_voice=voice,
        retry_policy=settings.build_stage_retry_policy(max_retries_override=retries),
        narration_sync_config=settings.build_narration_sync_config(),
        checkpoint_db=run_dir / "checkpoints.db",
        resume=resume_flag,
    )

    summary = Table(title="Pipeline Summary")
    summary.add_column("Field", style="bold")
    summary.add_column("Value")
    summary.add_row("Status", str(final_state.get("status")))
    summary.add_row("Attempts", f"{final_state.get('attempt')} / {retries}")
    summary.add_row(
        "Memory Hits / Saved (M+/M-)",
        f"{final_state.get('memory_pos_hits', 0)}/{final_state.get('memory_neg_hits', 0)} hits | "
        f"{final_state.get('memory_saved_pos', 0)}/{final_state.get('memory_saved_neg', 0)} saved",
    )
    summary.add_row(
        "Precheck Catches",
        f"{final_state.get('precheck_catches', 0)} ({final_state.get('precheck_ms_total', 0.0):.2f} ms)",
    )
    summary.add_row("Layout Probe Catches", str(final_state.get("layout_probe_catches", 0)))
    summary.add_row(
        "VLM Rejections / Score",
        f"{final_state.get('vlm_rejections', 0)} / {final_state.get('last_vlm_score') or 'N/A'}",
    )
    summary.add_row(
        "Tokens (prompt / completion)",
        f"{final_state.get('total_prompt_tokens', 0)} / {final_state.get('total_completion_tokens', 0)}",
    )
    if narration:
        nar_file = run_dir / "narration.json"
        nar_info = "enabled"
        if nar_file.exists():
            import json as _json

            nar_data = _json.loads(nar_file.read_text(encoding="utf-8"))
            nar_info = f"{nar_data.get('voice')} ({nar_data.get('total_duration_sec')}s, {len(nar_data.get('beats', []))} beats)"
        summary.add_row("Voiceover (Edge TTS)", nar_info)
    summary.add_row("Video Path", str(final_state.get("video_path") or "None"))
    summary.add_row("Scene Code", str(run_dir / "scene.py"))
    summary.add_row("Trace Log", str(run_dir / "trace.json"))
    console.print(summary)

    if final_state.get("status") != "succeeded":
        console.print(f"[red]Last Error:[/red]\n{final_state.get('last_error', '')}")
        raise typer.Exit(code=1)


@app.command("eval")
def eval_cmd(
    benchmark: Path = typer.Option(Path("benchmarks/manim_bench_mini.json")),
    limit: int | None = typer.Option(None),
    difficulty: list[str] | None = typer.Option(None),
    category: list[str] | None = typer.Option(None),
    offset: int = typer.Option(0, min=0),
    task_id: list[str] | None = typer.Option(None, "--task-id"),
    resume: bool = typer.Option(False, "--resume/--no-resume"),
    run_name: str | None = typer.Option(None, "--run-name"),
    allow_code_drift: bool = typer.Option(False, "--allow-code-drift"),
    save_io: bool = typer.Option(False, "--save-io"),
    model: str | None = typer.Option(None),
    max_retries: int | None = typer.Option(None),
    out: Path = typer.Option(Path("eval_outputs")),
    timeout: int | None = typer.Option(None),
    quality: str | None = typer.Option(None),
    precheck: bool = typer.Option(True, "--precheck/--no-precheck"),
    layout_probe: bool = typer.Option(True, "--layout-probe/--no-layout-probe"),
    vlm: bool = typer.Option(True, "--vlm/--no-vlm"),
    memory: bool = typer.Option(True, "--memory/--no-memory"),
    memory_judge: bool | None = typer.Option(
        None,
        "--memory-judge/--no-memory-judge",
        help="Filter retrieved memories with a batch LLM judge.",
    ),
    fresh_memory: bool = typer.Option(False, "--fresh-memory"),
    memory_db: Path | None = typer.Option(None, "--memory-db"),
    freeze_memory: bool = typer.Option(False, "--freeze-memory/--no-freeze-memory"),
) -> None:
    """Evaluate one complete pipeline run and archive its trajectory."""
    load_dotenv()
    settings = load_settings()
    if resume and not run_name:
        raise typer.BadParameter("--resume requires --run-name")
    if fresh_memory and (freeze_memory or resume):
        raise typer.BadParameter(
            "--fresh-memory cannot be combined with --freeze-memory or --resume"
        )
    if vlm and not settings.has_vlm_config():
        raise typer.BadParameter(
            "VLM_API_KEY and VLM_MODEL are required; use --no-vlm to disable review"
        )
    if not benchmark.is_file():
        raise typer.BadParameter(f"Benchmark file not found: {benchmark}")
    tasks = load_benchmark(
        benchmark,
        limit=limit,
        difficulties=difficulty,
        categories=category,
        offset=offset,
        task_ids=task_id,
    )
    if not tasks:
        raise typer.BadParameter("No tasks match the filters")
    runner, default_model = _make_runner(timeout=timeout, quality=quality)
    _require_docker_ready(runner)
    gateway = settings.build_model_gateway()
    client = LiteLLMClient(gateway=gateway)
    reviewer = _make_vlm_reviewer(gateway=gateway) if vlm else None
    bank = _make_memory_bank(memory_db, gateway=gateway) if memory else None
    if fresh_memory and bank is not None:
        bank.clear()
    judge = settings.build_memory_judge(gateway, enabled=memory_judge) if memory else None
    chosen_model = model or default_model
    retries = max_retries or settings.max_retries
    policy = settings.build_stage_retry_policy(max_retries_override=retries)
    config = {
        "enable_precheck": precheck,
        "enable_layout_probe": layout_probe,
        "enable_vlm_review": vlm,
        "enable_memory": memory,
        "model": chosen_model,
        "vlm_model": reviewer.model if reviewer else None,
        "vlm_min_score": reviewer.min_score if reviewer else None,
        "vlm_num_frames": reviewer.num_frames if reviewer else None,
        "vlm_endpoint_hash": sha256((reviewer.api_base or "").encode()).hexdigest()
        if reviewer
        else None,
        "llm_temperature": client.temperature,
        "sandbox": runner.config.model_dump(),
        "retry_policy": policy.__dict__,
        "gateway_chat_policy": gateway.chat_policy.__dict__,
        "gateway_vision_policy": gateway.vision_policy.__dict__,
        "gateway_embedding_policy": gateway.embedding_policy.__dict__,
        "max_retries": retries,
        "memory_db": str(bank.db_path) if bank else None,
        "embedding_model": getattr(bank.embedder, "model", None) if bank else None,
        "embedding_endpoint_hash": (
            sha256(str(getattr(bank.embedder, "api_base", "") or "").encode()).hexdigest()
            if bank and bank.embedder
            else None
        ),
        "memory_top_k_pos": settings.memory_top_k_pos,
        "memory_top_k_neg": settings.memory_top_k_neg,
        "memory_min_relevance": settings.memory_min_relevance,
        "memory_judge_timeout": settings.memory_judge_timeout if judge else None,
        "freeze_memory": freeze_memory,
        "fresh_memory": fresh_memory,
        "save_io": save_io,
    }
    try:
        summary = run_benchmark(
            tasks=tasks,
            output_dir=out,
            runner=runner,
            llm_client=client,
            vlm_reviewer=reviewer,
            memory_bank=bank,
            model=chosen_model,
            max_retries=retries,
            enable_precheck=precheck,
            enable_layout_probe=layout_probe,
            enable_vlm_review=vlm,
            enable_memory=memory,
            memory_top_k_pos=settings.memory_top_k_pos,
            memory_top_k_neg=settings.memory_top_k_neg,
            memory_min_relevance=settings.memory_min_relevance,
            memory_judge=judge,
            memory_coarse_top_k_pos=settings.memory_coarse_top_k_pos,
            memory_coarse_top_k_neg=settings.memory_coarse_top_k_neg,
            memory_coarse_min_relevance=settings.memory_coarse_min_relevance,
            run_id=run_name,
            resume=resume,
            freeze_memory=freeze_memory,
            benchmark_name=benchmark.name,
            retry_policy=policy,
            save_io=save_io,
            allow_code_drift=allow_code_drift,
            config_snapshot=config,
            gateway=gateway,
        )
    except (ValueError, FileExistsError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(f"[green]Run saved:[/green] {out / (summary.run_id or '')}")
    console.print(
        f"Pipeline {summary.passed_count}/{summary.total_tasks}; visual {summary.visual_pass_rate}"
    )


@app.command("serve")
def serve_cmd(
    host: str = typer.Option("127.0.0.1", help="Bind host address."),
    port: int = typer.Option(8000, help="HTTP server port."),
    out: Path = typer.Option(Path("outputs/studio"), help="Directory for studio job artifacts."),
) -> None:
    """Start the FastAPI + LangGraph SSE studio server for multi-scene live preview."""
    import uvicorn

    from manim_harness.server.app import create_app

    load_dotenv()
    runner, default_model = _make_runner()
    fastapi_app = create_app(
        output_base=out,
        runner=runner,
        default_model=default_model,
    )
    console.print(f"[bold green]manim-harness Studio running at[/bold green] http://{host}:{port}")
    uvicorn.run(fastapi_app, host=host, port=port)


@app.command("report")
def report_cmd(
    run_dir: Path | None = typer.Argument(None),
    compare: tuple[Path, Path] | None = typer.Option(None, "--compare"),
    grade: bool = typer.Option(False, "--grade"),
    force: bool = typer.Option(False, "--force"),
    judge_model: str | None = typer.Option(None, "--judge-model"),
    judge_api_base: str | None = typer.Option(None, "--judge-api-base"),
    judge_api_key: str | None = typer.Option(None, "--judge-api-key"),
    judge_min_score: int | None = typer.Option(None, "--judge-min-score"),
    benchmark: Path | None = typer.Option(None, "--benchmark"),
) -> None:
    """Report one run or compare two run directories."""
    if compare:
        left, right = compare
        base = load_run_summary(left)
        target = load_run_summary(right)
        text = render_run_comparison_markdown(base, target)
        path = right / "comparison.md"
        path.write_text(text, encoding="utf-8")
        console.print(text)
        console.print(f"[green]Comparison saved:[/green] {path}")
        return
    if run_dir is None:
        raise typer.BadParameter("Provide a run directory or --compare <run_a> <run_b>")
    if not (run_dir / "summary.json").is_file() and any(
        (run_dir / name / "summary.json").is_file() for name in ("v0", "v1", "v2", "v3")
    ):
        summaries = load_eval_summaries(run_dir)
        text = render_ablation_markdown(summaries)
        (run_dir / "ablation_report.md").write_text(text, encoding="utf-8")
        console.print(text)
        return
    summary = (
        EvalSummary.model_validate_json((run_dir / "summary.json").read_text(encoding="utf-8"))
        if grade
        else load_run_summary(run_dir)
    )
    if grade:
        load_dotenv()
        settings = load_settings()
        resolved_model = judge_model or settings.judge_model or settings.vlm_model
        resolved_key = judge_api_key or settings.judge_api_key or settings.vlm_api_key
        if not resolved_key:
            raise typer.BadParameter("JUDGE_API_KEY or VLM_API_KEY is required")
        if judge_api_base is not None:
            resolved_api_base: str | None = judge_api_base.strip() or None
        elif settings.judge_api_base.strip():
            resolved_api_base = settings.judge_api_base.strip()
        elif resolved_model == settings.vlm_model:
            resolved_api_base = settings.vlm_api_base
        else:
            resolved_api_base = None
        resolved_min_score = (
            judge_min_score
            if judge_min_score is not None
            else (
                settings.judge_min_score
                if (judge_model or settings.judge_model.strip())
                else settings.vlm_min_score
            )
        )
        reviewer = VLMVisualReviewer(
            model=resolved_model,
            api_key=resolved_key,
            api_base=resolved_api_base,
            min_score=resolved_min_score,
            sandbox_image=settings.sandbox_image,
            gateway=settings.build_model_gateway(),
        )
        if resolved_model == summary.config_snapshot.get("vlm_model"):
            console.print(
                "[yellow]Judge model matches the in-loop VLM; use a different model for independent review.[/yellow]"
            )
        source = benchmark or Path("benchmarks") / (summary.benchmark_name or "")
        tasks = {t.id: t for t in load_benchmark(source)} if source.is_file() else {}
        summary = grade_summary_with_vlm(
            summary, tasks, reviewer, run_dir, force=force, judge_model=resolved_model
        )
    text = render_run_markdown(summary)
    (run_dir / "report.md").write_text(text, encoding="utf-8")
    console.print(text)
