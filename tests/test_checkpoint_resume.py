"""Tests for persistent SQLite checkpointing and node-level resume in run_pipeline."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from manim_harness.agent.checkpoint import SQLiteCheckpointSaver
from manim_harness.agent.graph import run_pipeline
from manim_harness.sandbox.docker_runner import SandboxResult
from manim_harness.verify.layout_probe import LayoutProbeResult
from manim_harness.verify.vlm_reviewer import VLMReviewResult

CLEAN_CODE_V1 = """```python
from manim import *

class DemoScene(Scene):
    def construct(self):
        t = Text("Attempt 1")
        self.play(Write(t))
```"""

CLEAN_CODE_V2 = """```python
from manim import *

class DemoScene(Scene):
    def construct(self):
        t = Text("Attempt 2")
        self.play(Write(t))
```"""


class FakeLLMClient:
    def __init__(self, responses: list[tuple[str, int, int]]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]], model: str) -> tuple[str, int, int]:
        self.calls.append(messages)
        return self._responses.pop(0)


def test_sqlite_checkpoint_saver_roundtrip_across_instances(tmp_path: Path) -> None:
    db_path = tmp_path / "checkpoints.db"
    saver1 = SQLiteCheckpointSaver(db_path)

    cfg = {"configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}}
    ckpt1 = {
        "v": 4,
        "id": "ckpt-0001",
        "ts": "2026-12-14T00:00:00+00:00",
        "channel_values": {"prompt": "demo", "attempt": 1},
        "channel_versions": {"prompt": "0001", "attempt": "0001"},
        "versions_seen": {},
    }
    saved_cfg1 = saver1.put(cfg, ckpt1, {"source": "loop", "step": 1}, {"prompt": "0001", "attempt": "0001"})
    saver1.put_writes(saved_cfg1, [("last_error", "err1"), ("last_error", "err2")], task_id="task-a")
    # Re-applying with non-negative indices is idempotent
    saver1.put_writes(saved_cfg1, [("last_error", "err1-ignored")], task_id="task-a")

    ckpt2 = {
        "v": 4,
        "id": "ckpt-0002",
        "ts": "2026-12-14T00:01:00+00:00",
        "channel_values": {"prompt": "demo", "attempt": 2},
        "channel_versions": {"prompt": "0001", "attempt": "0002"},
        "versions_seen": {},
    }
    saver1.put(saved_cfg1, ckpt2, {"source": "loop", "step": 2}, {"attempt": "0002"})

    # Simulate process restart with a fresh SQLiteCheckpointSaver instance
    saver2 = SQLiteCheckpointSaver(db_path)
    assert saver2.has_checkpoint("thread-1")
    latest = saver2.get_tuple(cfg)
    assert latest is not None
    assert latest.checkpoint["id"] == "ckpt-0002"
    assert latest.checkpoint["channel_values"] == {"prompt": "demo", "attempt": 2}
    assert latest.parent_config is not None
    assert latest.parent_config["configurable"]["checkpoint_id"] == "ckpt-0001"

    first = saver2.get_tuple(saved_cfg1)
    assert first is not None
    assert first.checkpoint["channel_values"] == {"prompt": "demo", "attempt": 1}
    assert len(first.pending_writes) == 2
    assert [w[2] for w in first.pending_writes] == ["err1", "err2"]

    listed = list(saver2.list({"configurable": {"thread_id": "thread-1"}}, filter={"step": 1}))
    assert len(listed) == 1
    assert listed[0].checkpoint["id"] == "ckpt-0001"

    saver2.delete_thread("thread-1")
    assert not saver2.has_checkpoint("thread-1")
    assert saver2.get_tuple(cfg) is None


def test_crash_in_vlm_review_resumes_without_rerunning_generate_or_render(tmp_path: Path) -> None:
    db_path = tmp_path / "checkpoints.db"
    video = tmp_path / "DemoScene.mp4"
    video.write_bytes(b"video-v1")

    llm1 = FakeLLMClient([(CLEAN_CODE_V1, 100, 40)])
    runner1 = MagicMock()
    runner1.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=video,
        duration_seconds=1.2,
        layout_probe=LayoutProbeResult(passed=True, frames_checked=2, violations=[]),
    )
    vlm1 = MagicMock()
    vlm1.review.side_effect = RuntimeError("VLM network drop")

    with pytest.raises(RuntimeError, match="VLM network drop"):
        run_pipeline(
            prompt="Draw a circle",
            output_dir=tmp_path,
            runner=runner1,
            llm_client=llm1,
            vlm_reviewer=vlm1,
            enable_memory=False,
            checkpoint_db=db_path,
        )

    assert len(llm1.calls) == 1
    assert runner1.run.call_count == 1
    assert vlm1.review.call_count == 1
    # Backup must be preserved when checkpoint_db is active so resume can still roll back
    assert (tmp_path / ".best_scene.mp4").is_file()

    # Resume in fresh objects: generate and render must NOT run again
    llm2 = FakeLLMClient([])
    runner2 = MagicMock()
    vlm2 = MagicMock()
    vlm2.review.return_value = VLMReviewResult(
        passed=True,
        score=9,
        prompt_tokens=150,
        completion_tokens=30,
    )

    state = run_pipeline(
        prompt="Draw a circle",
        output_dir=tmp_path,
        runner=runner2,
        llm_client=llm2,
        vlm_reviewer=vlm2,
        enable_memory=False,
        checkpoint_db=db_path,
        resume=True,
    )

    assert state["status"] == "succeeded"
    assert state["last_vlm_score"] == 9
    assert len(llm2.calls) == 0
    assert runner2.run.call_count == 0
    assert vlm2.review.call_count == 1
    assert not (tmp_path / ".best_scene.mp4").exists()


def test_resume_after_fix_crash_preserves_best_artifact_rollback(tmp_path: Path) -> None:
    db_path = tmp_path / "checkpoints.db"
    video = tmp_path / "DemoScene.mp4"
    video.write_bytes(b"good-v1-video")

    llm1_calls = 0

    class CrashOnFixLLM:
        def complete(self, messages: list[dict[str, str]], model: str) -> tuple[str, int, int]:
            nonlocal llm1_calls
            llm1_calls += 1
            if llm1_calls == 1:
                return CLEAN_CODE_V1, 100, 40
            raise RuntimeError("Fix LLM outage")

    runner1 = MagicMock()
    runner1.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=video,
        duration_seconds=1.1,
        layout_probe=LayoutProbeResult(passed=True, frames_checked=2, violations=[]),
    )
    vlm1 = MagicMock()
    vlm1.review.return_value = VLMReviewResult(
        passed=False,
        score=6,
        issues=["Minor label issue"],
        fix_suggestion="Adjust label",
        formatted_feedback="VLM score=6",
        prompt_tokens=100,
        completion_tokens=20,
    )

    with pytest.raises(RuntimeError, match="Fix LLM outage"):
        run_pipeline(
            prompt="Draw a wave",
            output_dir=tmp_path,
            runner=runner1,
            llm_client=CrashOnFixLLM(),
            vlm_reviewer=vlm1,
            max_retries=2,
            enable_memory=False,
            checkpoint_db=db_path,
        )

    assert (tmp_path / ".best_scene.mp4").read_bytes() == b"good-v1-video"

    # Resume from `fix`: Attempt 2 produces worse video (score 4) and exhausts retries
    def render_v2(*args, **kwargs) -> SandboxResult:
        video.write_bytes(b"worse-v2-video")
        return SandboxResult(
            success=True,
            exit_code=0,
            video_path=video,
            duration_seconds=1.2,
            layout_probe=LayoutProbeResult(passed=True, frames_checked=2, violations=[]),
        )

    runner2 = MagicMock()
    runner2.run.side_effect = render_v2
    vlm2 = MagicMock()
    vlm2.review.return_value = VLMReviewResult(
        passed=False,
        score=4,
        issues=["Regressed layout"],
        fix_suggestion="Undo",
        formatted_feedback="VLM score=4",
        prompt_tokens=100,
        completion_tokens=20,
    )
    llm2 = FakeLLMClient([(CLEAN_CODE_V2, 120, 40)])

    final_state = run_pipeline(
        prompt="Draw a wave",
        output_dir=tmp_path,
        runner=runner2,
        llm_client=llm2,
        vlm_reviewer=vlm2,
        max_retries=2,
        enable_memory=False,
        checkpoint_db=db_path,
        resume=True,
    )

    assert final_state["status"] == "failed_max_retries"
    assert final_state["used_best_rollback"] is True
    assert final_state["last_vlm_score"] == 6
    assert Path(str(final_state["video_path"])).read_bytes() == b"good-v1-video"
    assert "Attempt 1" in final_state["current_code"]
    assert not (tmp_path / ".best_scene.mp4").exists()


def test_resume_with_on_event_streams_only_resumed_nodes(tmp_path: Path) -> None:
    db_path = tmp_path / "checkpoints.db"
    video = tmp_path / "DemoScene.mp4"
    video.write_bytes(b"video-stream")

    runner1 = MagicMock()
    runner1.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=video,
        duration_seconds=1.0,
        layout_probe=LayoutProbeResult(passed=True, frames_checked=1, violations=[]),
    )
    vlm1 = MagicMock()
    vlm1.review.side_effect = RuntimeError("Transient vision error")

    with pytest.raises(RuntimeError, match="Transient vision error"):
        run_pipeline(
            prompt="Stream test",
            output_dir=tmp_path,
            runner=runner1,
            llm_client=FakeLLMClient([(CLEAN_CODE_V1, 50, 20)]),
            vlm_reviewer=vlm1,
            enable_memory=False,
            checkpoint_db=db_path,
        )

    events: list[dict] = []
    vlm2 = MagicMock()
    vlm2.review.return_value = VLMReviewResult(
        passed=True,
        score=8,
        prompt_tokens=90,
        completion_tokens=25,
    )

    state = run_pipeline(
        prompt="Stream test",
        output_dir=tmp_path,
        runner=MagicMock(),
        llm_client=FakeLLMClient([]),
        vlm_reviewer=vlm2,
        enable_memory=False,
        checkpoint_db=db_path,
        resume=True,
        on_event=events.append,
    )

    nodes = [ev["node"] for ev in events if ev.get("type") == "node_update"]
    assert nodes == ["vlm_review", "distill_memory"]
    assert state["status"] == "succeeded"


def test_resume_edge_cases(tmp_path: Path) -> None:
    # 1. Missing checkpoint raises ValueError
    with pytest.raises(ValueError, match="Cannot resume"):
        run_pipeline(
            prompt="No ckpt",
            output_dir=tmp_path / "empty_run",
            runner=MagicMock(),
            llm_client=FakeLLMClient([]),
            resume=True,
        )

    # 2. Already completed run skips execution cleanly
    done_dir = tmp_path / "done_run"
    done_dir.mkdir()
    video = done_dir / "DemoScene.mp4"
    video.write_bytes(b"done-video")
    vlm_ok = MagicMock()
    vlm_ok.review.return_value = VLMReviewResult(passed=True, score=9, prompt_tokens=10, completion_tokens=5)
    runner_ok = MagicMock()
    runner_ok.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=video,
        duration_seconds=1.0,
        layout_probe=LayoutProbeResult(passed=True, frames_checked=1, violations=[]),
    )
    first_state = run_pipeline(
        prompt="Already done",
        output_dir=done_dir,
        runner=runner_ok,
        llm_client=FakeLLMClient([(CLEAN_CODE_V1, 50, 20)]),
        vlm_reviewer=vlm_ok,
        enable_memory=False,
        checkpoint_db=done_dir / "checkpoints.db",
    )
    assert first_state["status"] == "succeeded"

    resumed_done = run_pipeline(
        prompt="Already done",
        output_dir=done_dir,
        runner=MagicMock(),
        llm_client=FakeLLMClient([]),
        vlm_reviewer=MagicMock(),
        enable_memory=False,
        checkpoint_db=done_dir / "checkpoints.db",
        resume=True,
    )
    assert resumed_done["status"] == "succeeded"
    assert resumed_done["last_vlm_score"] == 9

    # 3. Missing video when resuming into vlm_review raises FileNotFoundError
    missing_dir = tmp_path / "missing_video_run"
    missing_dir.mkdir()
    missing_video = missing_dir / "DemoScene.mp4"
    missing_video.write_bytes(b"temp-video")
    runner_m = MagicMock()
    runner_m.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=missing_video,
        duration_seconds=1.0,
        layout_probe=LayoutProbeResult(passed=True, frames_checked=1, violations=[]),
    )
    vlm_fail = MagicMock()
    vlm_fail.review.side_effect = RuntimeError("Crash")
    with pytest.raises(RuntimeError, match="Crash"):
        run_pipeline(
            prompt="Missing video",
            output_dir=missing_dir,
            runner=runner_m,
            llm_client=FakeLLMClient([(CLEAN_CODE_V1, 50, 20)]),
            vlm_reviewer=vlm_fail,
            enable_memory=False,
            checkpoint_db=missing_dir / "checkpoints.db",
        )
    missing_video.unlink()
    with pytest.raises(FileNotFoundError, match="rendered video missing"):
        run_pipeline(
            prompt="Missing video",
            output_dir=missing_dir,
            runner=MagicMock(),
            llm_client=FakeLLMClient([]),
            vlm_reviewer=MagicMock(),
            enable_memory=False,
            checkpoint_db=missing_dir / "checkpoints.db",
            resume=True,
        )
