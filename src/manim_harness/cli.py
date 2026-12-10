"""CLI entrypoint for manim-harness."""

from __future__ import annotations

import subprocess
import uuid
from pathlib import Path
from typing import Optional

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from manim_harness.agent.graph import run_pipeline
from manim_harness.config import load_settings
from manim_harness.eval.runner import (
    EvalSummary,
    effective_render_pass_stats,
    effective_visual_pass_stats,
    grade_summary_with_vlm,
    load_benchmark,
    load_eval_summaries,
    render_ablation_markdown,
    render_comparison_markdown,
    run_benchmark,
)
from manim_harness.memory.episodic_memory import DualChannelMemoryBank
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
    image: Optional[str] = None,
    timeout: Optional[int] = None,
    quality: Optional[str] = None,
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


def _make_vlm_reviewer() -> VLMVisualReviewer:
    settings = load_settings()
    return VLMVisualReviewer(
        model=settings.vlm_model,
        api_key=settings.vlm_api_key,
        api_base=settings.vlm_api_base,
        min_score=settings.vlm_min_score,
        sandbox_image=settings.sandbox_image,
    )


def _make_memory_bank(db_path: Optional[Path] = None) -> DualChannelMemoryBank:
    settings = load_settings()
    return DualChannelMemoryBank(db_path=db_path or Path(settings.memory_db_path))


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


def _print_eval_summary(summary: EvalSummary) -> None:
    table = Table(title=f"Evaluation Summary ({summary.variant})")
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    table.add_row("Model", summary.model)
    table.add_row("Tasks", str(summary.total_tasks))
    table.add_row(
        "Pass@1",
        f"{summary.pass_at_1_count}/{summary.total_tasks} ({summary.pass_at_1_rate:.1%})",
    )
    table.add_row(
        "Overall Pass",
        f"{summary.passed_count}/{summary.total_tasks} ({summary.pass_overall_rate:.1%})",
    )
    table.add_row(
        "Zero-Overlap Rate",
        f"{summary.zero_overlap_rate:.1%}" if summary.zero_overlap_rate is not None else "N/A",
    )
    table.add_row("Avg Attempts", f"{summary.avg_attempts:.2f}")
    table.add_row("Precheck Catches", str(summary.total_precheck_catches))
    table.add_row("Layout Probe Catches", str(summary.total_layout_probe_catches))
    table.add_row(
        "VLM Rejections / Avg Score",
        f"{summary.total_vlm_rejections} / "
        f"{f'{summary.avg_vlm_score:.2f}' if summary.avg_vlm_score is not None else 'N/A'}",
    )
    table.add_row(
        "Memory Hits / Saved",
        f"{summary.total_memory_hits} / {summary.total_memory_saved}",
    )
    table.add_row("Avg Render Seconds / Task", f"{summary.avg_render_seconds:.2f}s")
    table.add_row(
        "Total Tokens (P / C)",
        f"{summary.total_prompt_tokens} / {summary.total_completion_tokens}",
    )
    console.print(table)


def _print_ablation_table(summaries: list[EvalSummary]) -> None:
    if not summaries:
        return
    table = Table(title="Multi-Variant Ablation Summary")
    table.add_column("Metric", style="bold")
    for s in summaries:
        table.add_column(s.variant.upper(), justify="right")

    table.add_row(
        "Render Pass",
        *[
            f"{c}/{t} ({r:.1%})"
            for c, t, r in (effective_render_pass_stats(s) for s in summaries)
        ],
    )
    table.add_row(
        "Visual Pass",
        *[
            f"{v[0]}/{v[1]} ({v[2]:.1%})" if v is not None else "N/A"
            for v in (effective_visual_pass_stats(s) for s in summaries)
        ],
    )
    table.add_row(
        "Avg VLM Score",
        *[f"{s.avg_vlm_score:.2f}" if s.avg_vlm_score is not None else "N/A" for s in summaries],
    )
    table.add_row(
        "Pass@1",
        *[f"{s.pass_at_1_count}/{s.total_tasks} ({s.pass_at_1_rate:.1%})" for s in summaries],
    )
    table.add_row(
        "Overall Pass",
        *[f"{s.passed_count}/{s.total_tasks} ({s.pass_overall_rate:.1%})" for s in summaries],
    )
    table.add_row(
        "Zero-Overlap",
        *[
            f"{s.zero_overlap_rate:.1%}" if s.zero_overlap_rate is not None else "N/A"
            for s in summaries
        ],
    )
    table.add_row("Avg Attempts", *[f"{s.avg_attempts:.2f}" for s in summaries])
    table.add_row("Precheck Catches", *[str(s.total_precheck_catches) for s in summaries])
    table.add_row("Layout Catches", *[str(s.total_layout_probe_catches) for s in summaries])
    table.add_row("VLM Rejections", *[str(s.total_vlm_rejections) for s in summaries])
    table.add_row(
        "Memory Hits/Saved",
        *[f"{s.total_memory_hits}/{s.total_memory_saved}" for s in summaries],
    )
    table.add_row("Avg Render (s)", *[f"{s.avg_render_seconds:.2f}s" for s in summaries])
    table.add_row(
        "Total Tokens",
        *[str(s.total_prompt_tokens + s.total_completion_tokens) for s in summaries],
    )
    console.print(table)


@memory_app.command("stats")
def memory_stats(
    db: Optional[Path] = typer.Option(None, help="Path to episodic memory SQLite DB."),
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


def _print_ablation_table(summaries: list[EvalSummary]) -> None:
    if not summaries:
        return
    table = Table(title="Multi-Variant Ablation Summary")
    table.add_column("Metric", style="bold")
    for s in summaries:
        table.add_column(s.variant.upper(), justify="right")

    table.add_row(
        "Render Pass",
        *[
            f"{c}/{t} ({r:.1%})"
            for c, t, r in (effective_render_pass_stats(s) for s in summaries)
        ],
    )
    table.add_row(
        "Visual Pass",
        *[
            f"{v[0]}/{v[1]} ({v[2]:.1%})" if v is not None else "N/A"
            for v in (effective_visual_pass_stats(s) for s in summaries)
        ],
    )
    table.add_row(
        "Avg VLM Score",
        *[f"{s.avg_vlm_score:.2f}" if s.avg_vlm_score is not None else "N/A" for s in summaries],
    )
    table.add_row(
        "Pass@1",
        *[f"{s.pass_at_1_count}/{s.total_tasks} ({s.pass_at_1_rate:.1%})" for s in summaries],
    )
    table.add_row(
        "Overall Pass",
        *[f"{s.passed_count}/{s.total_tasks} ({s.pass_overall_rate:.1%})" for s in summaries],
    )
    table.add_row(
        "Zero-Overlap",
        *[
            f"{s.zero_overlap_rate:.1%}" if s.zero_overlap_rate is not None else "N/A"
            for s in summaries
        ],
    )
    table.add_row("Avg Attempts", *[f"{s.avg_attempts:.2f}" for s in summaries])
    table.add_row("Precheck Catches", *[str(s.total_precheck_catches) for s in summaries])
    table.add_row("Layout Catches", *[str(s.total_layout_probe_catches) for s in summaries])
    table.add_row("VLM Rejections", *[str(s.total_vlm_rejections) for s in summaries])
    table.add_row(
        "Memory Hits/Saved",
        *[f"{s.total_memory_hits}/{s.total_memory_saved}" for s in summaries],
    )
    table.add_row("Avg Render (s)", *[f"{s.avg_render_seconds:.2f}s" for s in summaries])
    table.add_row(
        "Total Tokens",
        *[str(s.total_prompt_tokens + s.total_completion_tokens) for s in summaries],
    )
    console.print(table)


@memory_app.command("list")
def memory_list(
    channel: Optional[str] = typer.Option(None, help="Filter by channel: positive or negative."),
    limit: int = typer.Option(10, help="Maximum entries to show."),
    db: Optional[Path] = typer.Option(None, help="Path to episodic memory SQLite DB."),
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


def _print_ablation_table(summaries: list[EvalSummary]) -> None:
    if not summaries:
        return
    table = Table(title="Multi-Variant Ablation Summary")
    table.add_column("Metric", style="bold")
    for s in summaries:
        table.add_column(s.variant.upper(), justify="right")

    table.add_row(
        "Render Pass",
        *[
            f"{c}/{t} ({r:.1%})"
            for c, t, r in (effective_render_pass_stats(s) for s in summaries)
        ],
    )
    table.add_row(
        "Visual Pass",
        *[
            f"{v[0]}/{v[1]} ({v[2]:.1%})" if v is not None else "N/A"
            for v in (effective_visual_pass_stats(s) for s in summaries)
        ],
    )
    table.add_row(
        "Avg VLM Score",
        *[f"{s.avg_vlm_score:.2f}" if s.avg_vlm_score is not None else "N/A" for s in summaries],
    )
    table.add_row(
        "Pass@1",
        *[f"{s.pass_at_1_count}/{s.total_tasks} ({s.pass_at_1_rate:.1%})" for s in summaries],
    )
    table.add_row(
        "Overall Pass",
        *[f"{s.passed_count}/{s.total_tasks} ({s.pass_overall_rate:.1%})" for s in summaries],
    )
    table.add_row(
        "Zero-Overlap",
        *[
            f"{s.zero_overlap_rate:.1%}" if s.zero_overlap_rate is not None else "N/A"
            for s in summaries
        ],
    )
    table.add_row("Avg Attempts", *[f"{s.avg_attempts:.2f}" for s in summaries])
    table.add_row("Precheck Catches", *[str(s.total_precheck_catches) for s in summaries])
    table.add_row("Layout Catches", *[str(s.total_layout_probe_catches) for s in summaries])
    table.add_row("VLM Rejections", *[str(s.total_vlm_rejections) for s in summaries])
    table.add_row(
        "Memory Hits/Saved",
        *[f"{s.total_memory_hits}/{s.total_memory_saved}" for s in summaries],
    )
    table.add_row("Avg Render (s)", *[f"{s.avg_render_seconds:.2f}s" for s in summaries])
    table.add_row(
        "Total Tokens",
        *[str(s.total_prompt_tokens + s.total_completion_tokens) for s in summaries],
    )
    console.print(table)


@memory_app.command("clear")
def memory_clear(
    db: Optional[Path] = typer.Option(None, help="Path to episodic memory SQLite DB."),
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


def _print_ablation_table(summaries: list[EvalSummary]) -> None:
    if not summaries:
        return
    table = Table(title="Multi-Variant Ablation Summary")
    table.add_column("Metric", style="bold")
    for s in summaries:
        table.add_column(s.variant.upper(), justify="right")

    table.add_row(
        "Render Pass",
        *[
            f"{c}/{t} ({r:.1%})"
            for c, t, r in (effective_render_pass_stats(s) for s in summaries)
        ],
    )
    table.add_row(
        "Visual Pass",
        *[
            f"{v[0]}/{v[1]} ({v[2]:.1%})" if v is not None else "N/A"
            for v in (effective_visual_pass_stats(s) for s in summaries)
        ],
    )
    table.add_row(
        "Avg VLM Score",
        *[f"{s.avg_vlm_score:.2f}" if s.avg_vlm_score is not None else "N/A" for s in summaries],
    )
    table.add_row(
        "Pass@1",
        *[f"{s.pass_at_1_count}/{s.total_tasks} ({s.pass_at_1_rate:.1%})" for s in summaries],
    )
    table.add_row(
        "Overall Pass",
        *[f"{s.passed_count}/{s.total_tasks} ({s.pass_overall_rate:.1%})" for s in summaries],
    )
    table.add_row(
        "Zero-Overlap",
        *[
            f"{s.zero_overlap_rate:.1%}" if s.zero_overlap_rate is not None else "N/A"
            for s in summaries
        ],
    )
    table.add_row("Avg Attempts", *[f"{s.avg_attempts:.2f}" for s in summaries])
    table.add_row("Precheck Catches", *[str(s.total_precheck_catches) for s in summaries])
    table.add_row("Layout Catches", *[str(s.total_layout_probe_catches) for s in summaries])
    table.add_row("VLM Rejections", *[str(s.total_vlm_rejections) for s in summaries])
    table.add_row(
        "Memory Hits/Saved",
        *[f"{s.total_memory_hits}/{s.total_memory_saved}" for s in summaries],
    )
    table.add_row("Avg Render (s)", *[f"{s.avg_render_seconds:.2f}s" for s in summaries])
    table.add_row(
        "Total Tokens",
        *[str(s.total_prompt_tokens + s.total_completion_tokens) for s in summaries],
    )
    console.print(table)


@app.command("build-sandbox")
def build_sandbox(
    dockerfile: Path = typer.Option(Path("docker/Dockerfile"), help="Path to sandbox Dockerfile."),
    tag: Optional[str] = typer.Option(None, help="Docker image tag (defaults to SANDBOX_IMAGE)."),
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
    model: Optional[str] = typer.Option(None, help="LiteLLM model identifier."),
    max_retries: Optional[int] = typer.Option(None, help="Maximum render/fix attempts."),
    out: Path = typer.Option(Path("outputs"), help="Base directory for generated artifacts."),
    timeout: Optional[int] = typer.Option(None, help="Sandbox render timeout in seconds."),
    quality: Optional[str] = typer.Option(None, help="Manim quality flag (ql/qm/qh)."),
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
    narration: bool = typer.Option(
        False,
        "--narration/--no-narration",
        help="Generate free Edge TTS voiceover, constrain Manim timing to speech durations, and mux audio.",
    ),
    voice: Optional[str] = typer.Option(
        None,
        help="Edge TTS voice name (defaults to auto-detect ZH/EN, e.g. zh-CN-XiaoxiaoNeural).",
    ),
) -> None:
    """Run the LangGraph self-healing pipeline for a single prompt."""
    load_dotenv()
    settings = load_settings()
    runner, default_model = _make_runner(timeout=timeout, quality=quality)
    _require_docker_ready(runner)
    vlm_reviewer = _make_vlm_reviewer()
    memory_bank = _make_memory_bank() if memory else None

    chosen_model = model or default_model
    retries = max_retries or settings.max_retries
    run_dir = out / f"run_{uuid.uuid4().hex[:8]}"

    if memory:
        variant = "V3 (+Episodic Memory M+/M-)"
    elif layout_probe or vlm:
        variant = "V2 (+Geometry Probe + VLM)"
    elif precheck:
        variant = "V1 (+AST Precheck)"
    else:
        variant = "V0 (Baseline)"

    console.print(f"[bold]Running {variant}[/bold] model={chosen_model} max_retries={retries}")
    console.print(f"[dim]Output directory:[/dim] {run_dir}")

    final_state = run_pipeline(
        prompt=prompt,
        output_dir=run_dir,
        runner=runner,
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
        enable_narration=narration,
        tts_voice=voice,
    )

    summary = Table(title=f"Pipeline Summary ({variant})")
    summary.add_column("Field", style="bold")
    summary.add_column("Value")
    summary.add_row("Variant", variant)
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
    benchmark: Path = typer.Option(
        Path("benchmarks/manim_bench_mini.json"),
        help="Path to benchmark JSON file.",
    ),
    variant: str = typer.Option(
        "v3",
        help="Evaluation variant: v0, v1, v2, v3, compare (v0 vs v3), or all (v0..v3).",
    ),
    limit: Optional[int] = typer.Option(None, help="Limit number of tasks to run."),
    difficulty: Optional[list[str]] = typer.Option(
        None,
        help="Filter tasks by difficulty (easy, medium, hard).",
    ),
    model: Optional[str] = typer.Option(None, help="LiteLLM model identifier."),
    max_retries: Optional[int] = typer.Option(None, help="Maximum attempts per task."),
    out: Path = typer.Option(Path("eval_outputs"), help="Directory for evaluation artifacts."),
    timeout: Optional[int] = typer.Option(None, help="Sandbox render timeout in seconds."),
    quality: Optional[str] = typer.Option(None, help="Manim quality flag (ql/qm/qh)."),
    fresh_memory: bool = typer.Option(
        False,
        "--fresh-memory",
        help="Clear the episodic memory bank before running v3.",
    ),
) -> None:
    """Run batch benchmark evaluation for v0, v1, v2, v3, compare, or all variants."""
    load_dotenv()
    settings = load_settings()
    runner, default_model = _make_runner(timeout=timeout, quality=quality)
    _require_docker_ready(runner)
    vlm_reviewer = _make_vlm_reviewer()
    memory_bank = _make_memory_bank()

    if not benchmark.exists():
        console.print(f"[red]Benchmark file not found:[/red] {benchmark}")
        raise typer.Exit(code=1)

    normalized = variant.strip().lower()
    if normalized not in {"v0", "v1", "v2", "v3", "compare", "all"}:
        console.print("[red]Invalid --variant.[/red] Choose from: v0, v1, v2, v3, compare, all.")
        raise typer.Exit(code=1)

    tasks = load_benchmark(benchmark, limit=limit, difficulties=difficulty)
    if not tasks:
        console.print("[yellow]No tasks matched the filter criteria.[/yellow]")
        raise typer.Exit(code=1)

    chosen_model = model or default_model
    retries = max_retries or settings.max_retries
    console.print(
        f"[bold]Running benchmark[/bold] tasks={len(tasks)} variant={normalized} "
        f"model={chosen_model} max_retries={retries}"
    )

    if fresh_memory and normalized in {"v3", "compare", "all"}:
        memory_bank.clear()
        console.print(f"[dim]Cleared episodic memory bank for fresh V3 run:[/dim] {memory_bank.db_path}")

    def _run_variant(v_name: str) -> EvalSummary:
        summary = run_benchmark(
            tasks=tasks,
            output_dir=out,
            runner=runner,
            vlm_reviewer=vlm_reviewer if v_name in {"v2", "v3"} else None,
            memory_bank=memory_bank if v_name == "v3" else None,
            model=chosen_model,
            max_retries=retries,
            enable_precheck=v_name in {"v1", "v2", "v3"},
            enable_layout_probe=v_name in {"v2", "v3"},
            enable_vlm_review=v_name in {"v2", "v3"},
            enable_memory=v_name == "v3",
            memory_top_k_pos=settings.memory_top_k_pos,
            memory_top_k_neg=settings.memory_top_k_neg,
            memory_min_relevance=settings.memory_min_relevance,
            variant=v_name,
        )
        _print_eval_summary(summary)
        return summary

    if normalized in {"v0", "v1", "v2", "v3"}:
        _run_variant(normalized)
        console.print(f"[dim]Saved report:[/dim] {out / normalized / 'report.md'}")
        return

    if normalized == "compare":
        v0_summary = _run_variant("v0")
        v3_summary = _run_variant("v3")
        comparison_md = render_comparison_markdown(v0_summary, v3_summary)
        comparison_path = out / "comparison.md"
        comparison_path.write_text(comparison_md, encoding="utf-8")
        console.print(f"[green]Comparison saved:[/green] {comparison_path}")
        return

    summaries = [_run_variant(v_name) for v_name in ("v0", "v1", "v2", "v3")]
    _print_ablation_table(summaries)
    ablation_path = out / "ablation_report.md"
    ablation_path.write_text(render_ablation_markdown(summaries), encoding="utf-8")
    console.print(f"[green]Ablation report saved:[/green] {ablation_path}")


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
    vlm_reviewer = _make_vlm_reviewer()
    memory_bank = _make_memory_bank()
    fastapi_app = create_app(
        output_base=out,
        runner=runner,
        vlm_reviewer=vlm_reviewer,
        memory_bank=memory_bank,
        default_model=default_model,
    )
    console.print(
        f"[bold green]manim-harness Studio running at[/bold green] http://{host}:{port}"
    )
    uvicorn.run(fastapi_app, host=host, port=port)


@app.command("report")
def report_cmd(
    out: Path = typer.Option(
        Path("eval_outputs"),
        help="Directory containing per-variant summary.json outputs.",
    ),
    variants: Optional[list[str]] = typer.Option(
        None,
        "--variants",
        help="Variants to include (defaults to v0 v1 v2 v3).",
    ),
    grade_baseline: bool = typer.Option(
        False,
        "--grade-baseline",
        help="Run offline VLM review on ungraded baseline videos (e.g., v0/v1) for apples-to-apples visual scoring.",
    ),
    benchmark: Path = typer.Option(
        Path("benchmarks/manim_bench_mini.json"),
        help="Benchmark JSON used to look up prompts when --grade-baseline is enabled.",
    ),
) -> None:
    """Aggregate existing evaluation outputs into a multi-variant ablation report."""
    summaries = load_eval_summaries(out, variants=variants)
    if not summaries:
        console.print(f"[yellow]No variant summary.json files found in:[/yellow] {out}")
        raise typer.Exit(code=1)

    if grade_baseline:
        load_dotenv()
        vlm_reviewer = _make_vlm_reviewer()
        if not vlm_reviewer.api_key.strip():
            console.print(
                "[red]VLM_API_KEY is required when using --grade-baseline.[/red] "
                "Set it in .env or environment variables."
            )
            raise typer.Exit(code=1)
        tasks_by_id = (
            {t.id: t for t in load_benchmark(benchmark)} if benchmark.exists() else {}
        )
        summaries = [
            grade_summary_with_vlm(s, tasks_by_id, vlm_reviewer, out) for s in summaries
        ]

    _print_ablation_table(summaries)
    ablation_path = out / "ablation_report.md"
    ablation_path.write_text(render_ablation_markdown(summaries), encoding="utf-8")
    console.print(f"[green]Ablation report saved:[/green] {ablation_path}")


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
    vlm_reviewer = _make_vlm_reviewer()
    memory_bank = _make_memory_bank()
    fastapi_app = create_app(
        output_base=out,
        runner=runner,
        vlm_reviewer=vlm_reviewer,
        memory_bank=memory_bank,
        default_model=default_model,
    )
    console.print(
        f"[bold green]manim-harness Studio running at[/bold green] http://{host}:{port}"
    )
    uvicorn.run(fastapi_app, host=host, port=port)
