"""LangGraph V0/V1/V2/V3 self-healing loop with memory, precheck, layout probe, and VLM."""

from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Protocol

import litellm

from manim_harness.llm_retry import complete_with_retry
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from manim_harness.agent.prompts import (
    FIXER_USER_TEMPLATE,
    WRITER_SYSTEM_PROMPT,
    extract_python_code,
)
from manim_harness.agent.state import HarnessState
from manim_harness.audio.tts import (
    NarrationPlan,
    build_narration_plan,
    format_narration_timing_prompt,
    mux_audio_video,
    probe_media_duration,
    resolve_tts_voice,
)
from manim_harness.memory.episodic_memory import (
    DualChannelMemoryBank,
    extract_lessons_from_trace,
)
from manim_harness.precheck.ast_checker import ManimASTPrechecker
from manim_harness.sandbox.docker_runner import DockerSandboxRunner
from manim_harness.verify.vlm_reviewer import VLMVisualReviewer


class LLMClient(Protocol):
    """Minimal chat completion interface so graph tests can inject fake clients."""

    def complete(self, messages: list[dict[str, str]], model: str) -> tuple[str, int, int]:
        """Return (text, prompt_tokens, completion_tokens)."""
        ...


class LiteLLMClient:
    """Default LLM client backed by LiteLLM."""

    def __init__(
        self,
        temperature: float = 0.2,
        max_api_retries: int = 3,
        retry_base_delay: float = 2.0,
        timeout: float = 180.0,
    ) -> None:
        self.temperature = temperature
        self.max_api_retries = max_api_retries
        self.retry_base_delay = retry_base_delay
        self.timeout = timeout

    def complete(self, messages: list[dict[str, str]], model: str) -> tuple[str, int, int]:
        return complete_with_retry(
            litellm.completion,
            {
                "model": model,
                "messages": messages,
                "temperature": self.temperature,
                "timeout": self.timeout,
            },
            max_retries=self.max_api_retries,
            base_delay=self.retry_base_delay,
        )


def build_graph(
    runner: DockerSandboxRunner,
    llm_client: LLMClient,
    prechecker: Optional[ManimASTPrechecker] = None,
    vlm_reviewer: Optional[VLMVisualReviewer] = None,
    memory_bank: Optional[DualChannelMemoryBank] = None,
    enable_precheck: bool = True,
    enable_layout_probe: bool = False,
    enable_vlm_review: bool = False,
    enable_memory: bool = False,
    memory_top_k_pos: int = 2,
    memory_top_k_neg: int = 3,
    memory_min_relevance: float = 0.25,
    checkpointer: Optional[BaseCheckpointSaver] = None,
    cancel_event: Optional[threading.Event] = None,
    freeze_memory: bool = False,
):
    """Compile the LangGraph self-healing state machine (V0, V1, V2, or V3)."""
    resolved_prechecker = prechecker or ManimASTPrechecker()
    resolved_vlm = vlm_reviewer or VLMVisualReviewer()
    resolved_memory = memory_bank

    def retrieve_memory_node(state: HarnessState) -> dict[str, Any]:
        if not state.get("enable_memory", enable_memory) or resolved_memory is None:
            return {
                "retrieved_memory_context": "",
                "memory_pos_hits": 0,
                "memory_neg_hits": 0,
            }

        retrieved = resolved_memory.retrieve(
            state["prompt"],
            top_k_pos=memory_top_k_pos,
            top_k_neg=memory_top_k_neg,
            min_relevance=memory_min_relevance,
            read_only=freeze_memory,
        )
        return {
            "retrieved_memory_context": retrieved.formatted_context,
            "memory_pos_hits": len(retrieved.positives),
            "memory_neg_hits": len(retrieved.negatives),
        }

    def generate_node(state: HarnessState) -> dict[str, Any]:
        user_content = state["prompt"]
        mem_ctx = state.get("retrieved_memory_context", "").strip()
        if mem_ctx:
            user_content = (
                f"{user_content}\n\n"
                f"Apply these lessons retrieved from episodic memory:\n{mem_ctx}"
            )
        nar_ctx = state.get("narration_context", "").strip()
        if nar_ctx:
            user_content = f"{user_content}\n\n{nar_ctx}"

        messages = [
            {"role": "system", "content": WRITER_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        raw_text, p_toks, c_toks = llm_client.complete(messages, state["model"])
        code = extract_python_code(raw_text)
        return {
            "attempt": 0,
            "current_code": code,
            "last_error": "",
            "video_path": None,
            "status": "generated",
            "precheck_passed": False,
            "layout_passed": None,
            "vlm_passed": False,
            "total_prompt_tokens": state.get("total_prompt_tokens", 0) + p_toks,
            "total_completion_tokens": state.get("total_completion_tokens", 0) + c_toks,
        }

    def precheck_node(state: HarnessState) -> dict[str, Any]:
        if not state.get("enable_precheck", enable_precheck):
            return {"precheck_passed": True}

        res = resolved_prechecker.check(state["current_code"])
        ms_total = round(state.get("precheck_ms_total", 0.0) + res.duration_ms, 3)

        if res.passed:
            return {
                "precheck_passed": True,
                "precheck_ms_total": ms_total,
            }

        attempt = state.get("attempt", 0) + 1
        catches = state.get("precheck_catches", 0) + 1
        history = list(state.get("history", []))
        history.append(
            {
                "attempt": attempt,
                "stage": "precheck",
                "success": False,
                "exit_code": -2,
                "timed_out": False,
                "duration_seconds": round(res.duration_ms / 1000.0, 6),
                "error_summary": res.formatted_feedback,
                "video_path": None,
            }
        )
        status = (
            "failed_max_retries"
            if attempt >= state["max_retries"]
            else "precheck_failed"
        )
        return {
            "attempt": attempt,
            "precheck_passed": False,
            "precheck_catches": catches,
            "precheck_ms_total": ms_total,
            "status": status,
            "last_error": res.formatted_feedback,
            "history": history,
        }

    def render_node(state: HarnessState) -> dict[str, Any]:
        attempt = state.get("attempt", 0) + 1
        output_dir = Path(state["output_dir"])
        probe_on = state.get("enable_layout_probe", enable_layout_probe)
        vlm_on = state.get("enable_vlm_review", enable_vlm_review)

        run_kwargs: dict[str, Any] = (
            {"cancel_event": cancel_event} if cancel_event is not None else {}
        )
        result = runner.run(
            state["current_code"],
            output_dir=output_dir,
            enable_layout_probe=probe_on,
            **run_kwargs,
        )

        history = list(state.get("history", []))

        if not result.success:
            history.append(
                {
                    "attempt": attempt,
                    "stage": "render",
                    "success": False,
                    "exit_code": result.exit_code,
                    "timed_out": result.timed_out,
                    "duration_seconds": result.duration_seconds,
                    "error_summary": result.error_summary,
                    "video_path": None,
                }
            )
            status = (
                "failed_max_retries"
                if attempt >= state["max_retries"]
                else "render_failed"
            )
            return {
                "attempt": attempt,
                "status": status,
                "last_error": result.error_summary,
                "video_path": None,
                "layout_passed": False if probe_on else None,
                "history": history,
            }

        probe = result.layout_probe
        if probe_on and probe is not None and not probe.passed:
            catches = state.get("layout_probe_catches", 0) + 1
            history.append(
                {
                    "attempt": attempt,
                    "stage": "render",
                    "success": False,
                    "layout_passed": False,
                    "exit_code": result.exit_code,
                    "timed_out": False,
                    "duration_seconds": result.duration_seconds,
                    "error_summary": probe.formatted_feedback,
                    "video_path": str(result.video_path) if result.video_path else None,
                }
            )
            status = (
                "failed_max_retries"
                if attempt >= state["max_retries"]
                else "layout_failed"
            )
            return {
                "attempt": attempt,
                "status": status,
                "layout_passed": False,
                "layout_probe_catches": catches,
                "last_error": probe.formatted_feedback,
                "video_path": str(result.video_path) if result.video_path else None,
                "history": history,
            }

        layout_status: Optional[bool] = True if probe_on else None
        target_dur = state.get("target_duration_sec")
        if (
            target_dur is not None
            and target_dur > 0
            and result.video_path is not None
            and attempt < state["max_retries"]
        ):
            actual_dur = probe_media_duration(
                result.video_path, sandbox_image=runner.config.image
            )
            if actual_dur > 0 and abs(actual_dur - target_dur) > max(2.5, target_dur * 0.25):
                mismatch_msg = (
                    f"Audio-video duration mismatch: rendered video is {actual_dur:.2f}s "
                    f"vs narration {target_dur:.2f}s (diff {actual_dur - target_dur:+.2f}s). "
                    f"Adjust run_time and self.wait() durations to stay within +/-25% of {target_dur:.2f}s."
                )
                history.append(
                    {
                        "attempt": attempt,
                        "stage": "render",
                        "success": False,
                        "layout_passed": layout_status,
                        "exit_code": result.exit_code,
                        "timed_out": False,
                        "duration_seconds": result.duration_seconds,
                        "error_summary": mismatch_msg,
                        "video_path": str(result.video_path),
                    }
                )
                return {
                    "attempt": attempt,
                    "status": "duration_mismatch",
                    "layout_passed": layout_status,
                    "last_error": mismatch_msg,
                    "video_path": str(result.video_path),
                    "history": history,
                }
        history.append(
            {
                "attempt": attempt,
                "stage": "render",
                "success": True,
                "layout_passed": layout_status,
                "exit_code": result.exit_code,
                "timed_out": False,
                "duration_seconds": result.duration_seconds,
                "error_summary": "",
                "video_path": str(result.video_path) if result.video_path else None,
            }
        )
        next_status = "rendered_for_vlm" if vlm_on else "succeeded"
        return {
            "attempt": attempt,
            "status": next_status,
            "layout_passed": layout_status,
            "last_error": "",
            "video_path": str(result.video_path) if result.video_path else None,
            "history": history,
        }

    def vlm_review_node(state: HarnessState) -> dict[str, Any]:
        video_path_str = state.get("video_path")
        if not video_path_str:
            return {"status": "succeeded", "vlm_passed": True}

        rubric = str(state.get("vlm_rubric", "") or "").strip()
        review_extra: dict[str, Any] = {"rubric": rubric} if rubric else {}
        vlm_res = resolved_vlm.review(
            prompt=state["prompt"],
            video_path=Path(video_path_str),
            output_dir=Path(state["output_dir"]),
            **review_extra,
        )
        history = list(state.get("history", []))
        history.append(
            {
                "attempt": state["attempt"],
                "stage": "vlm_review",
                "success": vlm_res.passed,
                "score": vlm_res.score,
                "skipped": vlm_res.skipped,
                "error_summary": vlm_res.formatted_feedback,
            }
        )
        p_total = state.get("total_prompt_tokens", 0) + vlm_res.prompt_tokens
        c_total = state.get("total_completion_tokens", 0) + vlm_res.completion_tokens

        if vlm_res.passed:
            return {
                "status": "succeeded",
                "vlm_passed": True,
                "last_vlm_score": vlm_res.score,
                "total_prompt_tokens": p_total,
                "total_completion_tokens": c_total,
                "history": history,
            }

        rejections = state.get("vlm_rejections", 0) + 1
        status = (
            "failed_max_retries"
            if state["attempt"] >= state["max_retries"]
            else "vlm_failed"
        )
        return {
            "status": status,
            "vlm_passed": False,
            "vlm_rejections": rejections,
            "last_vlm_score": vlm_res.score,
            "last_error": vlm_res.formatted_feedback,
            "total_prompt_tokens": p_total,
            "total_completion_tokens": c_total,
            "history": history,
        }

    def fix_node(state: HarnessState) -> dict[str, Any]:
        user_msg = FIXER_USER_TEMPLATE.format(
            prompt=state["prompt"],
            code=state["current_code"],
            error=state["last_error"],
        )
        nar_ctx = state.get("narration_context", "").strip()
        if nar_ctx:
            user_msg = f"{user_msg}\n\n{nar_ctx}"
        prior_failures = [
            h for h in state.get("history", [])[:-1] if h.get("success") is False
        ][-2:]
        if prior_failures:
            hist_lines = ["Previous failed attempts (do NOT regress earlier fixes):"]
            for h in prior_failures:
                err_snippet = " ".join(str(h.get("error_summary", "") or "").split())[:220]
                hist_lines.append(
                    f"- Attempt {h.get('attempt')} [{h.get('stage', 'render')}]: {err_snippet}"
                )
            user_msg = f"{user_msg}\n\n" + "\n".join(hist_lines)
        messages = [
            {"role": "system", "content": WRITER_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        raw_text, p_toks, c_toks = llm_client.complete(messages, state["model"])
        fixed_code = extract_python_code(raw_text)
        return {
            "current_code": fixed_code,
            "status": "fixed",
            "precheck_passed": False,
            "layout_passed": None,
            "vlm_passed": False,
            "total_prompt_tokens": state.get("total_prompt_tokens", 0) + p_toks,
            "total_completion_tokens": state.get("total_completion_tokens", 0) + c_toks,
        }

    def distill_memory_node(state: HarnessState) -> dict[str, Any]:
        if (
            freeze_memory
            or not state.get("enable_memory", enable_memory)
            or resolved_memory is None
        ):
            return {"memory_saved_pos": 0, "memory_saved_neg": 0}

        positives, negatives = extract_lessons_from_trace(
            prompt=state["prompt"],
            history=state.get("history", []),
            final_code=state.get("current_code", ""),
            final_vlm_score=state.get("last_vlm_score"),
            status=state["status"],
        )
        for p in positives:
            resolved_memory.add_positive(
                topic=p["topic"],
                pattern=p["pattern"],
                code_snippet=p["code_snippet"],
                score=p["score"],
            )
        for n in negatives:
            resolved_memory.add_negative(
                topic=n["topic"],
                error_type=n["error_type"],
                lesson=n["lesson"],
                code_snippet=n["code_snippet"],
            )
        return {
            "memory_saved_pos": len(positives),
            "memory_saved_neg": len(negatives),
        }

    def route_after_precheck(state: HarnessState) -> Literal["render", "fix", "distill_memory"]:
        if state["precheck_passed"]:
            return "render"
        if state["attempt"] >= state["max_retries"]:
            return "distill_memory"
        return "fix"

    def route_after_render(state: HarnessState) -> Literal["vlm_review", "fix", "distill_memory"]:
        if state["status"] == "rendered_for_vlm":
            return "vlm_review"
        if state["status"] == "succeeded" or state["attempt"] >= state["max_retries"]:
            return "distill_memory"
        return "fix"

    def route_after_vlm(state: HarnessState) -> Literal["fix", "distill_memory"]:
        if state["status"] == "succeeded" or state["attempt"] >= state["max_retries"]:
            return "distill_memory"
        return "fix"

    builder = StateGraph(HarnessState)
    builder.add_node("retrieve_memory", retrieve_memory_node)
    builder.add_node("generate", generate_node)
    builder.add_node("precheck", precheck_node)
    builder.add_node("render", render_node)
    builder.add_node("vlm_review", vlm_review_node)
    builder.add_node("fix", fix_node)
    builder.add_node("distill_memory", distill_memory_node)

    builder.add_edge(START, "retrieve_memory")
    builder.add_edge("retrieve_memory", "generate")
    builder.add_edge("generate", "precheck")
    builder.add_conditional_edges(
        "precheck",
        route_after_precheck,
        {"render": "render", "fix": "fix", "distill_memory": "distill_memory"},
    )
    builder.add_conditional_edges(
        "render",
        route_after_render,
        {"vlm_review": "vlm_review", "fix": "fix", "distill_memory": "distill_memory"},
    )
    builder.add_conditional_edges(
        "vlm_review",
        route_after_vlm,
        {"fix": "fix", "distill_memory": "distill_memory"},
    )
    builder.add_edge("fix", "precheck")
    builder.add_edge("distill_memory", END)

    saver = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=saver)


def build_v0_graph(
    runner: DockerSandboxRunner,
    llm_client: LLMClient,
    checkpointer: Optional[BaseCheckpointSaver] = None,
    cancel_event: Optional[threading.Event] = None,
    freeze_memory: bool = False,
):
    """Backward-compatible V0 graph (precheck, layout probe, VLM, and memory disabled)."""
    return build_graph(
        runner=runner,
        llm_client=llm_client,
        enable_precheck=False,
        enable_layout_probe=False,
        enable_vlm_review=False,
        enable_memory=False,
        checkpointer=checkpointer,
    )


def run_pipeline(
    prompt: str,
    output_dir: Path,
    runner: DockerSandboxRunner,
    llm_client: Optional[LLMClient] = None,
    prechecker: Optional[ManimASTPrechecker] = None,
    vlm_reviewer: Optional[VLMVisualReviewer] = None,
    memory_bank: Optional[DualChannelMemoryBank] = None,
    model: str = "deepseek/deepseek-chat",
    max_retries: int = 3,
    enable_precheck: bool = True,
    enable_layout_probe: bool = False,
    enable_vlm_review: bool = False,
    enable_memory: bool = False,
    memory_top_k_pos: int = 2,
    memory_top_k_neg: int = 3,
    memory_min_relevance: float = 0.25,
    thread_id: Optional[str] = None,
    on_event: Optional[Callable[[dict[str, Any]], None]] = None,
    enable_narration: bool = False,
    tts_voice: Optional[str] = None,
    narration_builder: Optional[Callable[..., NarrationPlan]] = None,
    mux_fn: Optional[Callable[[Path, Path, Path], Optional[Path]]] = None,
    vlm_rubric: str = "",
    cancel_event: Optional[threading.Event] = None,
    freeze_memory: bool = False,
) -> dict[str, Any]:
    """Run the LangGraph self-healing loop and persist scene.py and trace.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    client = llm_client or LiteLLMClient()

    narration_plan: Optional[NarrationPlan] = None
    narration_context = ""
    nar_p_toks = 0
    nar_c_toks = 0
    if enable_narration:
        voice_hint = resolve_tts_voice(prompt, voice=tts_voice)
        if on_event is not None:
            on_event({"type": "narration_started", "voice": voice_hint})
        if narration_builder is not None:
            narration_plan = narration_builder(
                prompt=prompt,
                output_dir=output_dir,
                llm_client=client,
                model=model,
                voice=tts_voice,
            )
        else:
            narration_plan = build_narration_plan(
                prompt=prompt,
                output_dir=output_dir,
                llm_client=client,
                model=model,
                voice=tts_voice,
                sandbox_image=runner.config.image,
            )
        narration_context = format_narration_timing_prompt(narration_plan)
        nar_p_toks = narration_plan.prompt_tokens
        nar_c_toks = narration_plan.completion_tokens
        if on_event is not None:
            on_event(
                {
                    "type": "narration_ready",
                    "voice": narration_plan.voice,
                    "beats": len(narration_plan.beats),
                    "total_duration_sec": narration_plan.total_duration_sec,
                }
            )
    graph = build_graph(
        runner=runner,
        llm_client=client,
        prechecker=prechecker,
        vlm_reviewer=vlm_reviewer,
        memory_bank=memory_bank,
        enable_precheck=enable_precheck,
        enable_layout_probe=enable_layout_probe,
        enable_vlm_review=enable_vlm_review,
        enable_memory=enable_memory,
        memory_top_k_pos=memory_top_k_pos,
        memory_top_k_neg=memory_top_k_neg,
        memory_min_relevance=memory_min_relevance,
        cancel_event=cancel_event,
        freeze_memory=freeze_memory,
    )

    initial_state: HarnessState = {
        "prompt": prompt,
        "model": model,
        "max_retries": max_retries,
        "attempt": 0,
        "current_code": "",
        "last_error": "",
        "video_path": None,
        "status": "pending",
        "history": [],
        "total_prompt_tokens": nar_p_toks,
        "total_completion_tokens": nar_c_toks,
        "output_dir": str(output_dir),
        "enable_precheck": enable_precheck,
        "precheck_catches": 0,
        "precheck_ms_total": 0.0,
        "precheck_passed": False,
        "enable_layout_probe": enable_layout_probe,
        "enable_vlm_review": enable_vlm_review,
        "layout_probe_catches": 0,
        "vlm_rejections": 0,
        "last_vlm_score": None,
        "layout_passed": None,
        "vlm_passed": False,
        "enable_memory": enable_memory,
        "retrieved_memory_context": "",
        "memory_pos_hits": 0,
        "memory_neg_hits": 0,
        "memory_saved_pos": 0,
        "memory_saved_neg": 0,
        "narration_context": narration_context,
        "target_duration_sec": narration_plan.total_duration_sec if narration_plan else None,
        "vlm_rubric": vlm_rubric,
    }

    config = {"configurable": {"thread_id": thread_id or uuid.uuid4().hex}}
    if on_event is None:
        final_state: dict[str, Any] = graph.invoke(initial_state, config=config)
    else:
        for update in graph.stream(initial_state, config=config, stream_mode="updates"):
            if not isinstance(update, dict):
                continue
            for node_name, node_out in update.items():
                if isinstance(node_out, dict):
                    on_event(
                        {
                            "type": "node_update",
                            "node": node_name,
                            "attempt": node_out.get("attempt"),
                            "status": node_out.get("status"),
                            "precheck_passed": node_out.get("precheck_passed"),
                            "layout_passed": node_out.get("layout_passed"),
                            "vlm_passed": node_out.get("vlm_passed"),
                            "last_vlm_score": node_out.get("last_vlm_score"),
                            "memory_pos_hits": node_out.get("memory_pos_hits"),
                            "memory_neg_hits": node_out.get("memory_neg_hits"),
                            "last_error": str(node_out.get("last_error", "") or "")[:300],
                        }
                    )
        final_state = dict(graph.get_state(config).values)

    scene_path = output_dir / "scene.py"
    scene_path.write_text(final_state.get("current_code", ""), encoding="utf-8")

    if (
        narration_plan is not None
        and final_state.get("video_path")
        and narration_plan.audio_path
    ):
        muxer = mux_fn or (
            lambda vp, ap, out: mux_audio_video(
                vp, ap, out, sandbox_image=runner.config.image
            )
        )
        muxed = muxer(
            Path(str(final_state["video_path"])),
            Path(narration_plan.audio_path),
            output_dir / "GeneratedScene_narrated.mp4",
        )
        if muxed is not None and muxed.exists():
            final_state["video_path"] = str(muxed)

    if enable_memory:
        variant = "v3"
    elif enable_layout_probe or enable_vlm_review:
        variant = "v2"
    elif enable_precheck:
        variant = "v1"
    else:
        variant = "v0"

    trace_path = output_dir / "trace.json"
    trace_payload = {
        "variant": variant,
        "prompt": final_state.get("prompt"),
        "model": final_state.get("model"),
        "status": final_state.get("status"),
        "attempt": final_state.get("attempt"),
        "max_retries": final_state.get("max_retries"),
        "enable_precheck": enable_precheck,
        "enable_layout_probe": enable_layout_probe,
        "enable_vlm_review": enable_vlm_review,
        "enable_memory": enable_memory,
        "precheck_catches": final_state.get("precheck_catches", 0),
        "precheck_ms_total": final_state.get("precheck_ms_total", 0.0),
        "layout_probe_catches": final_state.get("layout_probe_catches", 0),
        "vlm_rejections": final_state.get("vlm_rejections", 0),
        "last_vlm_score": final_state.get("last_vlm_score"),
        "memory_pos_hits": final_state.get("memory_pos_hits", 0),
        "memory_neg_hits": final_state.get("memory_neg_hits", 0),
        "memory_saved_pos": final_state.get("memory_saved_pos", 0),
        "memory_saved_neg": final_state.get("memory_saved_neg", 0),
        "enable_narration": enable_narration,
        "tts_voice": narration_plan.voice if narration_plan else tts_voice,
        "narration_duration_sec": narration_plan.total_duration_sec if narration_plan else None,
        "narration_beats": len(narration_plan.beats) if narration_plan else 0,
        "video_path": final_state.get("video_path"),
        "total_prompt_tokens": final_state.get("total_prompt_tokens"),
        "total_completion_tokens": final_state.get("total_completion_tokens"),
        "history": final_state.get("history", []),
    }
    trace_path.write_text(json.dumps(trace_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return final_state


def run_v0_pipeline(
    prompt: str,
    output_dir: Path,
    runner: DockerSandboxRunner,
    llm_client: Optional[LLMClient] = None,
    model: str = "deepseek/deepseek-chat",
    max_retries: int = 3,
    thread_id: Optional[str] = None,
) -> dict[str, Any]:
    """Backward-compatible V0 pipeline wrapper (all enhancements disabled)."""
    return run_pipeline(
        prompt=prompt,
        output_dir=output_dir,
        runner=runner,
        llm_client=llm_client,
        model=model,
        max_retries=max_retries,
        enable_precheck=False,
        enable_layout_probe=False,
        enable_vlm_review=False,
        enable_memory=False,
        thread_id=thread_id,
    )
