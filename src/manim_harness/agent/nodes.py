"""LangGraph node handlers, runtime configuration, and routing functions."""

from __future__ import annotations

import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from manim_harness.agent.llm_client import LLMClient
from manim_harness.agent.prompts import (
    FIXER_USER_TEMPLATE,
    WRITER_SYSTEM_PROMPT,
    extract_python_code,
)
from manim_harness.agent.retry_policy import RetryStage, StageRetryPolicy
from manim_harness.agent.state import HarnessState
from manim_harness.audio.timeline import (
    NarrationSyncConfig,
    detect_timeline_overflows,
    parse_deduplicated_entries,
)
from manim_harness.audio.tts import probe_media_duration
from manim_harness.memory.episodic_memory import (
    DualChannelMemoryBank,
    distill_lessons_with_llm,
)
from manim_harness.memory.judge import MemoryRelevanceJudge
from manim_harness.precheck.ast_checker import ManimASTPrechecker
from manim_harness.sandbox.docker_runner import DockerSandboxRunner
from manim_harness.verify.vlm_reviewer import VLMVisualReviewer


@dataclass(frozen=True)
class GraphRuntimeConfig:
    """Runtime feature flags, retry budgets, and thresholds injected into HarnessNodeSet."""

    enable_precheck: bool = True
    enable_layout_probe: bool = True
    enable_vlm_review: bool = True
    enable_memory: bool = True
    memory_top_k_pos: int = 2
    memory_top_k_neg: int = 3
    memory_min_relevance: float = 0.25
    memory_coarse_top_k_pos: int = 5
    memory_coarse_top_k_neg: int = 5
    memory_coarse_min_relevance: float = 0.05
    freeze_memory: bool = False
    cancel_event: threading.Event | None = None
    retry_policy: StageRetryPolicy | None = None
    narration_sync_config: NarrationSyncConfig | None = None
    task_id: str | None = None
    scene_id: str | None = None
    save_io: bool = False


def _backup_best_video(video_path: Path, output_dir: Path) -> str | None:
    """Copy a rendered video to a hidden backup slot so retries cannot clobber it."""
    if not video_path.is_file():
        return None
    dest = output_dir / ".best_scene.mp4"
    shutil.copy2(video_path, dest)
    return str(dest)


def _budget_failure(reason: str) -> dict[str, Any]:
    return {
        "status": "failed_max_retries",
        "budget_exhausted_reason": reason,
        "last_error": reason,
        "_budget_blocked": True,
    }


class HarnessNodeSet:
    """Encapsulates all LangGraph node handlers with explicit injected dependencies."""

    def __init__(
        self,
        *,
        runner: DockerSandboxRunner,
        llm_client: LLMClient,
        prechecker: ManimASTPrechecker,
        vlm_reviewer: VLMVisualReviewer,
        memory_bank: DualChannelMemoryBank | None,
        config: GraphRuntimeConfig,
        memory_judge: MemoryRelevanceJudge | None = None,
    ) -> None:
        self.runner = runner
        self.llm_client = llm_client
        self.prechecker = prechecker
        self.vlm_reviewer = vlm_reviewer
        self.memory_bank = memory_bank
        self.memory_judge = memory_judge
        self.config = config

    def _resolve_policy(self, state: HarnessState) -> StageRetryPolicy:
        if self.config.retry_policy is not None:
            return self.config.retry_policy
        return StageRetryPolicy(max_total_attempts=state["max_retries"])

    def _record_stage_failure(
        self,
        state: HarnessState,
        stage: RetryStage,
        attempt: int,
        *,
        total_tokens: int | None = None,
    ) -> tuple[dict[str, int], bool, str]:
        failures = dict(state.get("stage_failures") or {})
        failures[stage] = failures.get(stage, 0) + 1
        tokens = (
            total_tokens
            if total_tokens is not None
            else (
                int(state.get("total_prompt_tokens", 0) or 0)
                + int(state.get("total_completion_tokens", 0) or 0)
            )
        )
        policy = self._resolve_policy(state)
        allowed, reason = policy.can_retry(
            stage=stage,
            stage_failures=failures[stage],
            total_attempts=attempt,
            total_tokens=tokens,
        )
        return failures, allowed, reason

    def retrieve_memory(self, state: HarnessState) -> dict[str, Any]:
        """Retrieve relevant positive/negative episodic memories for the prompt."""
        cfg = self.config
        policy = self._resolve_policy(state)
        prompt_tokens = state.get("total_prompt_tokens", 0)
        completion_tokens = state.get("total_completion_tokens", 0)
        details: dict[str, Any] = {
            "memory_judge_status": "disabled",
            "retrieved_memory_context": "",
            "retrieved_memory_ids": [],
            "memory_pos_hits": 0,
            "memory_neg_hits": 0,
        }
        reason = policy.token_budget_reason(prompt_tokens + completion_tokens)
        if reason:
            return {**details, **_budget_failure(reason)}
        if not state.get("enable_memory", cfg.enable_memory) or self.memory_bank is None:
            return details

        if self.memory_judge is None:
            retrieved = self.memory_bank.retrieve(
                state["prompt"],
                top_k_pos=cfg.memory_top_k_pos,
                top_k_neg=cfg.memory_top_k_neg,
                min_relevance=cfg.memory_min_relevance,
                read_only=cfg.freeze_memory,
            )
        else:
            pool = self.memory_bank.prepare_retrieval(state["prompt"])
            pos, neg = pool.rank(
                cfg.memory_coarse_top_k_pos,
                cfg.memory_coarse_top_k_neg,
                cfg.memory_coarse_min_relevance,
                wide=True,
            )
            result = self.memory_judge.filter_candidates(
                state["prompt"],
                pos,
                neg,
                cfg.memory_top_k_pos,
                cfg.memory_top_k_neg,
                fallback_candidates=lambda: pool.rank(
                    cfg.memory_top_k_pos, cfg.memory_top_k_neg, cfg.memory_min_relevance, wide=False
                ),
            )
            prompt_tokens += result.prompt_tokens
            completion_tokens += result.completion_tokens
            details.update(
                memory_judge_status=result.status,
                memory_judge_decisions=[d.model_dump() for d in result.decisions],
                fallback_reason=result.fallback_reason,
                total_prompt_tokens=prompt_tokens,
                total_completion_tokens=completion_tokens,
                _io_payload=result.io_payload if cfg.save_io else None,
            )
            # No generation means no injected memories, hits or utility feedback.
            reason = policy.token_budget_reason(prompt_tokens + completion_tokens)
            if reason:
                return {**details, **_budget_failure(reason)}
            retrieved = self.memory_bank.format_and_commit_retrieval(
                result.accepted_pos, result.accepted_neg, read_only=cfg.freeze_memory
            )
        return {
            **details,
            "retrieved_memory_context": retrieved.formatted_context,
            "retrieved_memory_ids": (
                [e.id for e in retrieved.positives] + [e.id for e in retrieved.negatives]
            ),
            "memory_pos_hits": len(retrieved.positives),
            "memory_neg_hits": len(retrieved.negatives),
        }

    def generate(self, state: HarnessState) -> dict[str, Any]:
        """Generate initial Manim scene code from prompt, memory, and narration timing."""
        user_content = state["prompt"]
        mem_ctx = state.get("retrieved_memory_context", "").strip()
        if mem_ctx:
            user_content = (
                f"{user_content}\n\nApply these lessons retrieved from episodic memory:\n{mem_ctx}"
            )
        nar_ctx = state.get("narration_context", "").strip()
        if nar_ctx:
            user_content = f"{user_content}\n\n{nar_ctx}"
        style_ctx = state.get("style_context", "").strip()
        if style_ctx:
            user_content = f"{user_content}\n\n{style_ctx}"

        messages = [
            {"role": "system", "content": WRITER_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        raw_text, p_toks, c_toks = self.llm_client.complete(messages, state["model"])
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
            "_io_payload": {"messages": messages, "raw_response": raw_text}
            if self.config.save_io
            else None,
        }

    def precheck(self, state: HarnessState) -> dict[str, Any]:
        """Run fast AST static precheck before invoking Docker rendering."""
        if not state.get("enable_precheck", self.config.enable_precheck):
            return {"precheck_passed": True}

        res = self.prechecker.check(state["current_code"])
        ms_total = round(state.get("precheck_ms_total", 0.0) + res.duration_ms, 3)

        if res.passed:
            return {
                "precheck_passed": True,
                "precheck_ms_total": ms_total,
                "precheck_warnings": [w.model_dump() for w in res.warnings],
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
        failures, can_retry, reason = self._record_stage_failure(state, "precheck", attempt)
        status = "precheck_failed" if can_retry else "failed_max_retries"
        return {
            "attempt": attempt,
            "precheck_passed": False,
            "precheck_catches": catches,
            "precheck_ms_total": ms_total,
            "status": status,
            "last_error": res.formatted_feedback,
            "history": history,
            "stage_failures": failures,
            "budget_exhausted_reason": reason
            if not can_retry
            else state.get("budget_exhausted_reason", ""),
        }

    def render(self, state: HarnessState) -> dict[str, Any]:
        """Render the scene inside Docker sandbox and verify geometry & duration."""
        self.last_layout_analyze_ms = 0.0
        self.last_duration_check_ms = 0.0
        self.last_duration_checked = False
        attempt = state.get("attempt", 0) + 1
        output_dir = Path(state["output_dir"])
        probe_on = state.get("enable_layout_probe", self.config.enable_layout_probe)
        vlm_on = state.get("enable_vlm_review", self.config.enable_vlm_review)

        run_kwargs: dict[str, Any] = (
            {"cancel_event": self.config.cancel_event}
            if self.config.cancel_event is not None
            else {}
        )
        if state.get("narration_beats_payload") is not None:
            run_kwargs["narration_beats"] = state["narration_beats_payload"]
        result = self.runner.run(
            state["current_code"],
            output_dir=output_dir,
            enable_layout_probe=probe_on,
            **run_kwargs,
        )
        self.last_layout_analyze_ms = float(getattr(result, "layout_analyze_ms", 0.0) or 0.0)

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
            failures, can_retry, reason = self._record_stage_failure(state, "render", attempt)
            status = "render_failed" if can_retry else "failed_max_retries"
            return {
                "attempt": attempt,
                "status": status,
                "last_error": result.error_summary,
                "video_path": None,
                "timeline_manifest": None,
                "layout_passed": False if probe_on else None,
                "history": history,
                "stage_failures": failures,
                "budget_exhausted_reason": (
                    reason if not can_retry else state.get("budget_exhausted_reason", "")
                ),
            }

        raw_manifest = getattr(result, "timeline_manifest", None)
        payload = state.get("narration_beats_payload") or {}
        expected_ids: set[int] = set()
        for k in payload.get("beats") or {}:
            try:
                expected_ids.add(int(k))
            except (TypeError, ValueError):
                continue
        recorded_ids: set[int] = set()
        if isinstance(raw_manifest, dict):
            for item in raw_manifest.get("entries", []):
                if isinstance(item, dict) and "beat_id" in item:
                    try:
                        recorded_ids.add(int(item["beat_id"]))
                    except (TypeError, ValueError):
                        continue
        sync_cfg = self.config.narration_sync_config or NarrationSyncConfig()
        use_beat_timeline = sync_cfg.sync_mode == "beat_timeline"
        has_complete_timeline = (
            use_beat_timeline and bool(expected_ids) and expected_ids.issubset(recorded_ids)
        )
        manifest_for_state = raw_manifest if has_complete_timeline else None

        best_updates: dict[str, Any] = {}
        if result.video_path is not None and (
            state.get("best_video_path") is None or state.get("best_vlm_score") is None
        ):
            backup = _backup_best_video(result.video_path, output_dir)
            if backup is not None:
                best_updates = {
                    "best_code": state["current_code"],
                    "best_video_path": backup,
                    "best_timeline_manifest": manifest_for_state,
                }

        probe = result.layout_probe
        if probe_on and (getattr(result, "layout_probe_missing", False) or probe is None):
            history.append(
                {
                    "attempt": attempt,
                    "stage": "layout_probe",
                    "success": False,
                    "error_summary": "Layout probe result missing or invalid",
                }
            )
            return {
                "attempt": attempt,
                "status": "failed_max_retries",
                "layout_passed": False,
                "video_path": str(result.video_path) if result.video_path else None,
                "last_error": "Layout probe result missing or invalid",
                "timeline_manifest": manifest_for_state,
                "visual_status": "ungraded",
                "history": history,
                **best_updates,
            }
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
            failures, can_retry, reason = self._record_stage_failure(state, "layout", attempt)
            status = "layout_failed" if can_retry else "failed_max_retries"
            return {
                "attempt": attempt,
                "status": status,
                "layout_passed": False,
                "layout_probe_catches": catches,
                "last_error": probe.formatted_feedback,
                "video_path": str(result.video_path) if result.video_path else None,
                "timeline_manifest": manifest_for_state,
                "history": history,
                "stage_failures": failures,
                "budget_exhausted_reason": (
                    reason if not can_retry else state.get("budget_exhausted_reason", "")
                ),
                **best_updates,
            }

        layout_status: bool | None = True if probe_on else None
        if (
            has_complete_timeline
            and sync_cfg.overflow_policy == "retry"
            and isinstance(raw_manifest, dict)
        ):
            entries = parse_deduplicated_entries(raw_manifest)
            self.last_duration_checked = True
            duration_start = time.perf_counter()
            overflow_msgs = detect_timeline_overflows(entries, config=sync_cfg)
            self.last_duration_check_ms += round((time.perf_counter() - duration_start) * 1000, 3)
            if overflow_msgs:
                failures, can_retry, reason = self._record_stage_failure(state, "duration", attempt)
                mismatch_msg = (
                    "Audio-video beat overflow detected:\n"
                    + "\n".join(f"- {m}" for m in overflow_msgs)
                    + "\nShorten animations inside those `with self.narration_beat(i):` blocks."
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
                        "video_path": str(result.video_path) if result.video_path else None,
                    }
                )
                return {
                    "attempt": attempt,
                    "status": "duration_mismatch" if can_retry else "failed_max_retries",
                    "duration_failed": True,
                    "layout_passed": layout_status,
                    "last_error": mismatch_msg,
                    "video_path": str(result.video_path) if result.video_path else None,
                    "timeline_manifest": manifest_for_state,
                    "history": history,
                    "stage_failures": failures,
                    "budget_exhausted_reason": reason if not can_retry else "",
                    **best_updates,
                }

        target_dur = state.get("target_duration_sec")
        if (
            not has_complete_timeline
            and target_dur is not None
            and target_dur > 0
            and result.video_path is not None
        ):
            self.last_duration_checked = True
            duration_start = time.perf_counter()
            actual_dur = probe_media_duration(
                result.video_path, sandbox_image=self.runner.config.image
            )
            self.last_duration_check_ms += round((time.perf_counter() - duration_start) * 1000, 3)
            if actual_dur > 0 and abs(actual_dur - target_dur) > max(2.5, target_dur * 0.25):
                failures, can_retry, reason = self._record_stage_failure(state, "duration", attempt)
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
                    "status": "duration_mismatch" if can_retry else "failed_max_retries",
                    "duration_failed": True,
                    "layout_passed": layout_status,
                    "last_error": mismatch_msg,
                    "video_path": str(result.video_path),
                    "history": history,
                    "stage_failures": failures,
                    "budget_exhausted_reason": reason if not can_retry else "",
                    **best_updates,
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
            "timeline_manifest": manifest_for_state,
            "history": history,
            **best_updates,
        }

    def vlm_review(self, state: HarnessState) -> dict[str, Any]:
        """Extract settled keyframes and evaluate visual quality via VLM."""
        reason = self._resolve_policy(state).token_budget_reason(
            state.get("total_prompt_tokens", 0) + state.get("total_completion_tokens", 0)
        )
        if reason:
            return {**_budget_failure(reason), "vlm_passed": False, "visual_status": "ungraded"}
        video_path_str = state.get("video_path")
        if not video_path_str:
            return {
                "status": "failed_max_retries",
                "vlm_passed": False,
                "visual_status": "ungraded",
            }

        rubric = str(state.get("vlm_rubric", "") or "").strip()
        review_extra: dict[str, Any] = {"rubric": rubric} if rubric else {}
        vlm_res = self.vlm_reviewer.review(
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

        best_updates: dict[str, Any] = {}
        if not vlm_res.skipped and vlm_res.score is not None:
            prev_best = state.get("best_vlm_score")
            if prev_best is None or vlm_res.score >= prev_best:
                backup = _backup_best_video(Path(video_path_str), Path(state["output_dir"]))
                if backup is not None:
                    best_updates = {
                        "best_code": state["current_code"],
                        "best_video_path": backup,
                        "best_vlm_score": vlm_res.score,
                        "best_timeline_manifest": state.get("timeline_manifest"),
                    }

        if vlm_res.passed:
            return {
                "status": "succeeded",
                "vlm_passed": True,
                "vlm_skipped": vlm_res.skipped,
                "visual_status": "ungraded" if vlm_res.skipped else "passed",
                "last_vlm_score": vlm_res.score,
                "total_prompt_tokens": p_total,
                "total_completion_tokens": c_total,
                "history": history,
                "_io_payload": vlm_res.io_payload if self.config.save_io else None,
                **best_updates,
            }

        rejections = state.get("vlm_rejections", 0) + (0 if vlm_res.skipped else 1)
        failures, can_retry, reason = self._record_stage_failure(
            state,
            "vlm",
            state["attempt"],
            total_tokens=p_total + c_total,
        )
        status = (
            "failed_max_retries"
            if vlm_res.skipped
            else "vlm_failed"
            if can_retry
            else "failed_max_retries"
        )
        return {
            "status": status,
            "vlm_passed": False,
            "vlm_skipped": vlm_res.skipped,
            "visual_status": "ungraded" if vlm_res.skipped else "failed",
            "vlm_rejections": rejections,
            "last_vlm_score": vlm_res.score,
            "last_error": vlm_res.formatted_feedback,
            "total_prompt_tokens": p_total,
            "total_completion_tokens": c_total,
            "history": history,
            "_io_payload": vlm_res.io_payload if self.config.save_io else None,
            "stage_failures": failures,
            "budget_exhausted_reason": (
                reason if not can_retry else state.get("budget_exhausted_reason", "")
            ),
            **best_updates,
        }

    def fix(self, state: HarnessState) -> dict[str, Any]:
        """Ask the LLM to fix the current Manim code using error and prior failure history."""
        user_msg = FIXER_USER_TEMPLATE.format(
            prompt=state["prompt"],
            code=state["current_code"],
            error=state["last_error"],
        )
        nar_ctx = state.get("narration_context", "").strip()
        if nar_ctx:
            user_msg = f"{user_msg}\n\n{nar_ctx}"
        style_ctx = state.get("style_context", "").strip()
        if style_ctx:
            user_msg = f"{user_msg}\n\n{style_ctx}"
        prior_failures = [h for h in state.get("history", [])[:-1] if h.get("success") is False][
            -2:
        ]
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
        raw_text, p_toks, c_toks = self.llm_client.complete(messages, state["model"])
        fixed_code = extract_python_code(raw_text)
        return {
            "current_code": fixed_code,
            # The next attempt has no rendered artifacts or score until its own checks run.
            "video_path": None,
            "timeline_manifest": None,
            "last_vlm_score": None,
            "status": "fixed",
            "precheck_passed": False,
            "layout_passed": None,
            "vlm_passed": False,
            "total_prompt_tokens": state.get("total_prompt_tokens", 0) + p_toks,
            "total_completion_tokens": state.get("total_completion_tokens", 0) + c_toks,
            "_io_payload": {"messages": messages, "raw_response": raw_text}
            if self.config.save_io
            else None,
        }

    def distill_memory(self, state: HarnessState) -> dict[str, Any]:
        """Record online utility feedback and distill M+/M- lessons if enabled."""
        if (
            self.config.freeze_memory
            or not state.get("enable_memory", self.config.enable_memory)
            or self.memory_bank is None
        ):
            return {"memory_saved_pos": 0, "memory_saved_neg": 0}

        used_ids = state.get("retrieved_memory_ids", [])
        if used_ids:
            self.memory_bank.record_outcome(
                used_ids,
                succeeded=(state["status"] == "succeeded"),
            )

        if self._resolve_policy(state).token_budget_reason(
            state.get("total_prompt_tokens", 0) + state.get("total_completion_tokens", 0)
        ):
            return {"memory_saved_pos": 0, "memory_saved_neg": 0, "_distill_skipped": True}

        positives, negatives, p_toks, c_toks = distill_lessons_with_llm(
            llm_client=self.llm_client,
            model=state["model"],
            prompt=state["prompt"],
            history=state.get("history", []),
            final_code=state.get("current_code", ""),
            final_vlm_score=state.get("last_vlm_score"),
            status=state["status"],
        )
        for p in positives:
            self.memory_bank.add_positive(
                topic=p["topic"],
                pattern=p["pattern"],
                code_snippet=p["code_snippet"],
                score=p["score"],
            )
        for n in negatives:
            self.memory_bank.add_negative(
                topic=n["topic"],
                error_type=n["error_type"],
                lesson=n["lesson"],
                code_snippet=n["code_snippet"],
            )
        return {
            "memory_saved_pos": len(positives),
            "memory_saved_neg": len(negatives),
            "total_prompt_tokens": state.get("total_prompt_tokens", 0) + p_toks,
            "total_completion_tokens": state.get("total_completion_tokens", 0) + c_toks,
        }


def route_after_precheck(state: HarnessState) -> Literal["render", "fix", "distill_memory"]:
    """Route from AST precheck to render, fix, or memory distillation."""
    if state["precheck_passed"]:
        return "render"
    if state["status"] == "failed_max_retries":
        return "distill_memory"
    return "fix"


def route_after_render(state: HarnessState) -> Literal["vlm_review", "fix", "distill_memory"]:
    """Route from Docker render/layout probe to VLM review, fix, or memory distillation."""
    if state["status"] == "rendered_for_vlm":
        return "vlm_review"
    if state["status"] in {"succeeded", "failed_max_retries"}:
        return "distill_memory"
    return "fix"


def route_after_vlm(state: HarnessState) -> Literal["fix", "distill_memory"]:
    """Route from VLM visual review to fix or memory distillation."""
    if state["status"] in {"succeeded", "failed_max_retries"}:
        return "distill_memory"
    return "fix"
